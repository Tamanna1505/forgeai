"""LLM access layer.

Design rule: the pipeline never trusts the model. Every structured call goes
through `json_call`, which (1) extracts JSON from messy output, (2) validates it
with a caller-supplied validator, (3) retries with the validation error fed
back, and (4) returns None so the caller can fall back to a deterministic
heuristic. Every call is logged, and charged against a budget.

Backends
  offline : no model. `available()` is False, so every stage uses its
            deterministic heuristic. Used for CI and for the committed demos
            produced in an environment without a model runtime.
  ollama  : http://localhost:11434 (/api/chat)
  openai  : any OpenAI-compatible server (llama.cpp server, vLLM, LM Studio...)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .text import estimate_tokens

PROMPT_DIR = Path(__file__).parent / "prompts"


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    max_tokens: int | None = None
    max_seconds: float | None = None
    tokens: int = 0
    calls: int = 0
    fallbacks: int = 0
    start: float = field(default_factory=time.time)
    by_stage: dict = field(default_factory=dict)

    def charge(self, stage: str, n: int):
        self.tokens += n
        self.calls += 1
        s = self.by_stage.setdefault(stage, {"tokens": 0, "calls": 0})
        s["tokens"] += n
        s["calls"] += 1

    def elapsed(self) -> float:
        return time.time() - self.start

    def remaining_fraction(self) -> float:
        fr = [1.0]
        if self.max_tokens:
            fr.append(1 - self.tokens / self.max_tokens)
        if self.max_seconds:
            fr.append(1 - self.elapsed() / self.max_seconds)
        return max(0.0, min(fr))

    def exhausted(self) -> bool:
        return self.remaining_fraction() <= 0.0

    def snapshot(self) -> dict:
        return {
            "tokens": self.tokens,
            "llm_calls": self.calls,
            "fallbacks_to_heuristic": self.fallbacks,
            "calls_denied_by_budget": getattr(self, "denied", 0),
            "elapsed_s": round(self.elapsed(), 2),
            "max_tokens": self.max_tokens,
            "max_seconds": self.max_seconds,
            "by_stage": self.by_stage,
        }


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text()


def render(template: str, variables: dict) -> str:
    out = template
    for k, v in variables.items():
        if not isinstance(v, str):
            v = json.dumps(v, indent=1, ensure_ascii=False)
        out = out.replace("{{" + k + "}}", v)
    return out


def extract_json(text: str) -> Any:
    """Pull the first parseable JSON object/array out of model output."""
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.M)
    try:
        return json.loads(t)
    except Exception:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = t.find(open_c)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(t)):
                c = t[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                    continue
                if c == '"':
                    in_str = True
                elif c == open_c:
                    depth += 1
                elif c == close_c:
                    depth -= 1
                    if depth == 0:
                        cand = t[start : i + 1]
                        for fix in (lambda s: s, lambda s: re.sub(r",\s*([}\]])", r"\1", s)):
                            try:
                                return json.loads(fix(cand))
                            except Exception:
                                pass
                        break
            start = t.find(open_c, start + 1)
    return None


class LLM:
    def __init__(self, backend: str = "offline", model: str | None = None, base_url: str | None = None,
                 temperature: float = 0.2, budget: Budget | None = None, log_path: str | Path | None = None,
                 timeout: float = 180.0, role: str = "worker", api_key: str | None = None):
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.budget = budget or Budget()
        self.log_path = Path(log_path) if log_path else None
        self.timeout = timeout
        self.role = role
        self.api_key = api_key
        if base_url:
            self.base_url = base_url.rstrip("/")
        elif backend == "ollama":
            self.base_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        elif backend == "openai":
            self.base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1").rstrip("/")
        else:
            self.base_url = None
        self._ok: bool | None = None

    # ------------------------------------------------------------------ info
    def describe(self) -> dict:
        return {"backend": self.backend, "model": self.model, "base_url": self.base_url, "role": self.role,
                "available": self.available()}

    def available(self) -> bool:
        if self.backend == "offline":
            return False
        if self._ok is None:
            self._ok = self._ping()
        return self._ok

    def _ping(self) -> bool:
        import requests
        try:
            if self.backend == "ollama":
                r = requests.get(self.base_url + "/api/tags", timeout=5)
            else:
                r = requests.get(self.base_url + "/models", timeout=5,
                                 headers=self._oa_headers())
            return r.status_code == 200
        except Exception:
            return False

    def _oa_headers(self):
        key = self.api_key or os.environ.get("OPENAI_API_KEY", "sk-local")
        return {"Authorization": f"Bearer {key}"}

    # ------------------------------------------------------------- raw calls
    def complete(self, prompt: str, system: str | None = None, stage: str = "", max_tokens: int = 900,
                 temperature: float | None = None, json_mode: bool = False) -> str | None:
        if not self.available():
            return None
        if self.budget.exhausted():
            # degrade, never crash: callers fall back to their deterministic heuristic
            self.budget.denied = getattr(self.budget, "denied", 0) + 1
            self._log({"stage": stage, "event": "budget_exhausted_denied"})
            return None
        import requests
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        temp = self.temperature if temperature is None else temperature
        t0 = time.time()
        text, used = None, None
        err = None
        try:
            if self.backend == "ollama":
                body = {"model": self.model, "messages": msgs, "stream": False,
                        "options": {"temperature": temp, "num_predict": max_tokens}}
                if json_mode:
                    body["format"] = "json"
                r = requests.post(self.base_url + "/api/chat", json=body, timeout=self.timeout)
                r.raise_for_status()
                d = r.json()
                text = d.get("message", {}).get("content", "")
                used = (d.get("prompt_eval_count") or 0) + (d.get("eval_count") or 0)
            else:
                body = {"model": self.model, "messages": msgs, "temperature": temp, "max_tokens": max_tokens}
                if json_mode:
                    body["response_format"] = {"type": "json_object"}
                r = requests.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout,
                                  headers=self._oa_headers())
                if r.status_code == 400 and json_mode:  # server without json mode support
                    body.pop("response_format", None)
                    r = requests.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout,
                                      headers=self._oa_headers())
                r.raise_for_status()
                d = r.json()
                text = d["choices"][0]["message"]["content"]
                used = (d.get("usage") or {}).get("total_tokens")
        except Exception as e:  # network / server errors are survivable
            err = f"{type(e).__name__}: {e}"
        if not used:
            used = estimate_tokens((system or "") + prompt) + estimate_tokens(text or "")
        self.budget.charge(stage or "unknown", used)
        self._log({"stage": stage, "ok": err is None, "error": err, "latency_s": round(time.time() - t0, 2),
                   "tokens": used, "prompt_sha": hashlib.sha1(prompt.encode()).hexdigest()[:10],
                   "prompt_head": prompt[:300], "response_head": (text or "")[:500]})
        return text

    def json_call(self, prompt_name: str, variables: dict, stage: str,
                  validate: Callable[[Any], str | None] | None = None, retries: int = 2,
                  system: str | None = None, max_tokens: int = 1200) -> Any:
        """Returns validated JSON or None (caller must then use its heuristic)."""
        if not self.available():
            return None
        prompt = render(load_prompt(prompt_name), variables)
        last_err = None
        for attempt in range(retries + 1):
            p = prompt if last_err is None else (
                prompt + f"\n\nYour previous answer was rejected: {last_err}\n"
                         "Return ONLY corrected JSON, no commentary.")
            raw = self.complete(p, system=system, stage=stage, max_tokens=max_tokens, json_mode=True)
            if raw is None and self.budget.exhausted():
                return None
            obj = extract_json(raw)
            if obj is None:
                last_err = "output was not valid JSON"
                continue
            err = validate(obj) if validate else None
            if err is None:
                self._log({"stage": stage, "event": "json_ok", "attempt": attempt})
                return obj
            last_err = err
        self.budget.fallbacks += 1
        self._log({"stage": stage, "event": "json_failed_fallback", "last_error": last_err})
        return None

    def _log(self, rec: dict):
        if not self.log_path:
            return
        rec = {"ts": round(time.time(), 2), "role": self.role, "model": self.model, **rec}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
