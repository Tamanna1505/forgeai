"""UI-independent logic for the web app (app.py), kept here so it can be tested without Streamlit."""
from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path

from .docs import SUPPORTED, load_folder
from .factory import build
from .intake import Interviewer, run_intake
from .llm import LLM

ROOT = Path(__file__).resolve().parent.parent
DEMOS = {
    "HR policy assistant (3 PDFs)": ("demos/hr_policy/brief.txt", "demos/hr_policy/docs"),
    "Ship-spares procurement (CSV + 3 PDFs)": ("demos/ship_spares/brief.txt", "demos/ship_spares/docs"),
    "IT helpdesk (Markdown + text)": (None, "tests/fixtures/it_helpdesk/docs"),
}
IT_BRIEF = ("Build a chatbot for IT helpdesk questions about laptops, passwords, VPN and printer setup "
            "for office employees.")
MAX_UPLOAD_FILES = 12
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def work_root() -> Path:
    p = Path(os.environ.get("FORGEAI_WORKDIR", Path(tempfile.gettempdir()) / "forgeai_runs"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def backend_from_env() -> dict:
    return {"backend": os.environ.get("FORGEAI_BACKEND", "offline"),
            "model": os.environ.get("FORGEAI_MODEL") or None,
            "base_url": os.environ.get("FORGEAI_BASE_URL") or None}


def demo_brief(name: str) -> str:
    bp, _ = DEMOS[name]
    return (ROOT / bp).read_text().strip() if bp else IT_BRIEF


def demo_docs(name: str) -> Path:
    return ROOT / DEMOS[name][1]


def save_uploads(files, dest: Path) -> list[str]:
    """files: objects with .name and .getvalue() (Streamlit UploadedFile). Returns saved names."""
    dest.mkdir(parents=True, exist_ok=True)
    saved, total = [], 0
    for f in list(files)[:MAX_UPLOAD_FILES]:
        name = Path(f.name).name  # never trust client paths
        if Path(name).suffix.lower() not in SUPPORTED or name.startswith("."):
            continue
        data = f.getvalue()
        total += len(data)
        if total > MAX_UPLOAD_BYTES:
            break
        (dest / name).write_bytes(data)
        saved.append(name)
    return saved


def new_job_dir(label: str = "run") -> Path:
    d = work_root() / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}-{label}"
    d.mkdir(parents=True)
    return d


def preview_questions(brief: str, docs_dir: str | Path, cfg: dict) -> tuple[list[dict], dict]:
    """Run intake once with defaults to obtain the interview questions the requester should answer."""
    docs = load_folder(docs_dir)
    if not docs:
        raise ValueError("no supported documents (pdf, txt, md, csv, docx, html, json)")
    llm = LLM(cfg["backend"], cfg.get("model"), cfg.get("base_url"), role="worker", api_key=cfg.get("api_key"))
    req = run_intake(brief, docs, llm, Interviewer("unattended"), lambda *a: None)
    qs = [{"id": c["id"], "q": c["q"], "default": c["a"]} for c in req["clarifications"]]
    return qs, req


class BuildJob:
    """Runs the factory in a background thread so the UI can stream progress from factory_log.jsonl."""

    def __init__(self, brief: str, docs_dir: str | Path, out_dir: Path, cfg: dict, answers: dict | None,
                 n_evals: int = 30, max_iter: int = 3, tournament: bool = True, max_seconds: float | None = None):
        self.out_dir = Path(out_dir)
        self.error = None
        self.done = False
        self.result = None
        self._kw = dict(brief=brief, docs_dir=str(docs_dir), out_dir=str(self.out_dir), backend=cfg["backend"],
                        model=cfg.get("model"), base_url=cfg.get("base_url"),
                        interview="file" if answers else "unattended", answers=answers, n_evals=n_evals,
                        max_iter=max_iter, tournament=tournament, max_seconds=max_seconds, quiet=True,
                        api_key=cfg.get("api_key"))
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            self.result = build(**self._kw)
        except BaseException as e:  # surface everything (incl. SystemExit) to the UI
            self.error = f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"
        finally:
            self.done = True

    def log_lines(self) -> list[dict]:
        p = self.out_dir / "factory_log.jsonl"
        if not p.exists():
            return []
        out = []
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
        return out


def run_summary(run_dir: str | Path) -> dict:
    d = Path(run_dir)
    sc = json.loads((d / "scorecard.json").read_text())
    rows = []
    for h in json.loads((d / "iterations.json").read_text()):
        if "scorecard" not in h:
            continue
        rows.append({"iteration": h["iteration"], "outcome": h["label"],
                     "change": "; ".join(f"{c['change']['path']} → {c['change']['new']}" for c in h.get("changes", [])
                                         if c.get("change") and not isinstance(c["change"]["new"], list)) or "–",
                     "dev": h["scorecard"]["dev_pass_rate"], "held_out": h["scorecard"]["holdout_pass_rate"],
                     "all": h["scorecard"]["pass_rate"],
                     "failures": ", ".join(f"{k}:{v}" for k, v in (h.get("failures") or {}).items() if k) or "none"})
    agent = json.loads((d / "agent.json").read_text())
    evals = json.loads((d / "evals.json").read_text())["cases"]
    results = {r["id"]: r for r in json.loads((d / "results_final.json").read_text())}
    cases = [{"id": c["id"], "type": c["type"], "split": c["split"], "question": c["question"],
              "expected": ", ".join(c.get("key_facts") or []) or ("(refuse)" if c["should_refuse"] else "(dynamic)"),
              "pass": results.get(c["id"], {}).get("pass"), "category": results.get(c["id"], {}).get("category")}
             for c in evals]
    return {"scorecard": sc["final"], "backends": sc["backends"], "iterations": rows, "cases": cases,
            "report_md": (d / "report.md").read_text(), "requirements_md": (d / "requirements.md").read_text(),
            "agent": agent, "baseline": rows[0]["all"] if rows else None}


def zip_run(run_dir: str | Path) -> bytes:
    d = Path(run_dir)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                z.write(p, Path(d.name) / p.relative_to(d))
    return buf.getvalue()


def list_agents(extra_dirs: list[str | Path] = ()) -> dict[str, str]:
    """label -> agent.json path, for committed demo runs and runs built in this session."""
    found = {}
    for p in sorted((ROOT / "runs").glob("*/agent.json")):
        found[f"demo · {p.parent.name}"] = str(p)
    for d in extra_dirs:
        p = Path(d) / "agent.json"
        if p.exists():
            found[f"built here · {Path(d).name}"] = str(p)
    return found
