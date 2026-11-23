"""Generic agent runtime: loads ANY ForgeAI agent definition and answers questions.

Two answer engines:
  llm        : system prompt + context + tool results -> JSON contract, then
               deterministic post-checks (citations must be real, numbers must be
               grounded). Falls back to extractive on invalid output.
  extractive : deterministic sentence selection from retrieved passages. Used by
               the offline backend and as the safety net for the llm engine.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .docs import chunk_documents, load_folder
from .llm import LLM, extract_json
from .retrieval import Index
from .text import STOPWORDS, content_tokens, normalize_text, numbers_in, split_sentences, stem, tokens
from .tools import run_tool

PRICE_COL = re.compile(r"price|cost|rate|amount", re.I)
LEAD_COL = re.compile(r"lead.?time", re.I)


class Agent:
    def __init__(self, definition: dict, base_dir: str | Path, llm: LLM | None = None):
        self.d = definition
        self.base = Path(base_dir)
        self.kdir = self.base / definition["knowledge"]["dir"]
        self.llm = llm
        self.docs = load_folder(self.kdir)
        self.reindex()

    @classmethod
    def load(cls, path: str | Path, llm: LLM | None = None) -> "Agent":
        p = Path(path)
        return cls(json.loads(p.read_text()), p.parent, llm)

    def reindex(self):
        r = self.d["retrieval"]
        self.chunks = chunk_documents(self.docs, r["chunk_strategy"], r["chunk_size"], r["chunk_overlap"],
                                      r.get("csv_rows_per_chunk", 1))
        self.index = Index(self.chunks)
        self._sig = json.dumps({k: r[k] for k in ("chunk_strategy", "chunk_size", "chunk_overlap")})

    def _ensure_index(self):
        r = self.d["retrieval"]
        if json.dumps({k: r[k] for k in ("chunk_strategy", "chunk_size", "chunk_overlap")}) != self._sig:
            self.reindex()

    # -------------------------------------------------------------- tools
    def _tool(self, name):
        return next((t for t in self.d["tools"] if t["name"] == name), None)

    def plan_tools(self, q: str) -> list[dict]:
        calls = []
        ql = q.lower()
        rows = []
        if self._tool("csv_lookup"):
            cfg = self._tool("csv_lookup")["config"]
            for f in [cfg["file"]] + cfg.get("other_files", []):
                res = run_tool("csv_lookup", {"query": q}, {"file": f}, str(self.kdir))
                if res.get("ok") and res.get("match") == "exact":
                    calls.append({"tool": "csv_lookup", "args": {"query": q, "file": f}, "result": res})
                    rows = res["rows"][:1]
                    break
        if self._tool("calculator"):
            m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:x|×|units?|pcs|pieces|nos|sets?|of)\b", ql) or \
                re.search(r"\border(?:ing)?\s+(\d+)\b", ql)
            expr = re.search(r"(\d[\d.,\s]*[+\-*/×x]\s*\d[\d.,\s+\-*/×x()]*)", q)
            if rows and m and re.search(r"cost|total|price|how much|value|spend", ql):
                pc = next((c for c in rows[0] if PRICE_COL.search(c)), None)
                if pc:
                    qty = m.group(1)
                    price = re.sub(r"[^\d.]", "", rows[0][pc])
                    calls.append({"tool": "calculator", "args": {"expression": f"{qty} * {price}"},
                                  "result": run_tool("calculator", {"expression": f"{qty} * {price}"}, {}, "")})
            elif expr and re.search(r"[+\-*/×]", expr.group(1)):
                e = expr.group(1).strip()
                calls.append({"tool": "calculator", "args": {"expression": e},
                              "result": run_tool("calculator", {"expression": e}, {}, "")})
        if self._tool("current_date") and re.search(
                r"\btoday\b|\bdate\b|when will|arrive|deliver(?:ed|y)? by|earliest|how long until|deadline", ql):
            off = 0
            if rows:
                lc = next((c for c in rows[0] if LEAD_COL.search(c)), None)
                if lc and re.sub(r"[^\d]", "", rows[0][lc]):
                    off = int(re.sub(r"[^\d]", "", rows[0][lc]))
            calls.append({"tool": "current_date", "args": {"offset_days": off},
                          "result": run_tool("current_date", {"offset_days": off}, {}, "")})
        if self._tool("weather") and re.search(r"weather|forecast|wind|temperature|rain", ql):
            m = re.search(r"\b(?:in|at|for|near)\s+([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+)*)", q)
            if m:
                calls.append({"tool": "weather", "args": {"location": m.group(1)},
                              "result": run_tool("weather", {"location": m.group(1)}, {}, "")})
        return calls

    @staticmethod
    def render_tool(c: dict) -> str:
        r = c["result"]
        if not r.get("ok"):
            return f"[{c['tool']}] error: {r.get('error')}"
        if c["tool"] == "csv_lookup":
            row = r["rows"][0]
            return f"[{r['file']}] " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in row.items()) + "."
        if c["tool"] == "calculator":
            return f"Calculation: {r['expression']} = {r['result']}."
        if c["tool"] == "current_date":
            s = f"Today is {r['today']} ({r['weekday']})."
            if r["offset_days"]:
                s += f" Adding {r['offset_days']} days gives {r['target_date']} ({r['target_weekday']})."
            return s
        if c["tool"] == "weather":
            cw = r.get("current") or {}
            return f"Weather in {r['location']}: {cw.get('temperature')}°C, wind {cw.get('windspeed')} km/h."
        return json.dumps(r)[:300]

    # ----------------------------------------------------------- answering
    def refuse(self, reason: str, trace: dict, calls=None, message: str | None = None) -> dict:
        return {"answer": message or self.d["policies"]["refusal_message"], "citations": [], "refused": True,
                "refusal_reason": reason, "tool_calls": calls or [], "confidence": 0.0, "trace": trace}

    def answer(self, q: str) -> dict:
        self._ensure_index()
        P, R = self.d["policies"], self.d["retrieval"]
        trace = {"engine": None, "retrieved": [], "context": ""}
        qt = set(tokens(q))
        for rule in P.get("refusal_rules", []):
            if all(t in qt for t in rule["all_terms"]):
                trace["engine"] = "refusal-rule"
                return self.refuse(f"must-refuse topic: {rule['topic']}", trace, message=rule.get("message"))
        calls = self.plan_tools(q)
        useful_calls = [c for c in calls if c["result"].get("ok")]
        sq = q
        if R.get("fuzzy_vocab"):
            import difflib
            vocab = list(self.index.idf)
            fixes = {}
            for w in re.findall(r"[A-Za-z][A-Za-z'-]+", q):
                t = stem(w.lower())
                if len(t) >= 4 and t not in self.index.idf and t not in STOPWORDS:
                    m = difflib.get_close_matches(t, vocab, n=1, cutoff=0.8)
                    if m:
                        fixes[w] = m[0]
            if fixes:  # correct in place: an appended correction would leave the typo depressing coverage
                sq = re.sub(r"[A-Za-z][A-Za-z'-]+", lambda mm: fixes.get(mm.group(0), mm.group(0)), q)
                trace["query_corrections"] = fixes
        hits = self.index.search(sq, R["top_k"], R["hybrid_alpha"], R.get("query_expansions"))
        trace["retrieved"] = [{"chunk": h.chunk.id, "score": h.score, "coverage": h.coverage} for h in hits]
        best = max((h.coverage for h in hits), default=0.0)
        ctx_parts = [h.chunk.display() for h in hits]
        tool_text = [self.render_tool(c) for c in useful_calls]
        trace["context"] = "\n".join(tool_text + ctx_parts)
        if R.get("oov_guard") and not useful_calls:
            import difflib
            qt = [t for t in content_tokens(q) if len(t) >= 4 and not t[0].isdigit()]
            vocab = self.index.idf
            oov = [t for t in qt if t not in vocab and not difflib.get_close_matches(t, list(vocab), n=1, cutoff=0.8)]
            if qt and len(oov) / len(qt) >= R.get("oov_ratio", 0.34) and best < 0.75:
                trace["engine"] = "oov-guard"
                return self.refuse(f"question terms {oov} never occur in the documents", trace, calls)
        if best < R["min_coverage"] and not useful_calls:
            trace["engine"] = "gate"
            return self.refuse(f"no passage covers the question (best coverage {best:.2f} < {R['min_coverage']})",
                               trace, calls)
        out = None
        if self.llm is not None and self.llm.available():
            if self.llm.budget.exhausted():
                trace["engine"] = "budget-exhausted"
            else:
                out = self._llm_answer(q, hits, tool_text, useful_calls, trace)
        if out is None:
            trace["engine"] = "extractive" if trace["engine"] is None else trace["engine"] + "->extractive-fallback"
            out = self._extractive(sq, hits, tool_text, useful_calls, best)
        out["tool_calls"] = [{"tool": c["tool"], "args": c["args"], "ok": c["result"].get("ok")} for c in calls]
        out["trace"] = trace
        return out

    def _extractive(self, q, hits, tool_text, calls, best) -> dict:
        P, R = self.d["policies"], self.d["retrieval"]
        exp = {stem(k.lower()): [stem(x.lower()) for x in v] for k, v in (R.get("query_expansions") or {}).items()}
        qterms = set(content_tokens(q))
        for t in list(qterms):
            qterms.update(exp.get(t, []))
        idf = self.index.idf
        cands = []
        tool_files = {c["result"].get("file") for c in calls if c["tool"] == "csv_lookup"}
        for rank, h in enumerate(hits):
            if h.chunk.heading == "row" and h.chunk.doc_id in tool_files:
                continue  # the exact row is already in the tool result; don't repeat table rows
            sents = split_sentences(h.chunk.text) if h.chunk.heading != "row" else [h.chunk.text]
            for s in sents:
                st = set(tokens(s)) | set(tokens(h.chunk.heading))
                ov = sum(idf.get(t, 1.0) for t in qterms & st)
                tot = sum(idf.get(t, 1.0) for t in qterms) or 1.0
                sc = ov / tot + (0.08 if numbers_in(s) else 0) + 0.05 * (len(hits) - rank) / len(hits)
                cands.append((sc, s, h))
        cands.sort(key=lambda x: -x[0])
        maxn = P.get("max_sentences", 3)
        chosen, seen = [], set()
        budget = maxn - (1 if tool_text else 0)
        if tool_text and any(c["tool"] == "csv_lookup" for c in calls):
            budget = min(budget, 1)  # exact table answer: at most one supporting document sentence
        top = cands[0][0] if cands else 0
        top_doc = cands[0][2].chunk.doc_id if cands else None
        for sc, s, h in cands:
            k = normalize_text(s)
            if k in seen or sc < max(0.25 if not tool_text else 0.5, 0.5 * top):
                continue
            if h.chunk.doc_id != top_doc and not (P.get("multi_source") and re.search(
                    r"\?.+\?|\b(both|compare|difference|versus|each of)\b|\band\s+(what|how|who|when|which|is|are|does|do|can)\b", q, re.I)):
                continue  # single-source answers unless the multi_source policy is on (avoids mixing suppliers/policies)
            seen.add(k)
            chosen.append((sc, s, h))
            if len(chosen) >= budget:
                break
        multipart = bool(re.search(r"\?.+\?|\b(both|compare|comparison|difference|versus|vs\.?|each of)\b|"
                                   r"\band\s+(what|how|who|when|which|where|is|are|does|do|can)\b", q, re.I))
        if P.get("multi_source") and chosen and multipart:
            docs_in = {h.chunk.doc_id for _, _, h in chosen}
            for sc, s, h in cands:
                if h.chunk.doc_id not in docs_in and h.coverage >= R["min_coverage"] * 0.8 and sc >= 0.25:
                    if len(chosen) >= budget:
                        chosen[-1] = (sc, s, h)
                    else:
                        chosen.append((sc, s, h))
                    break
        if not chosen and not tool_text:
            return self.refuse("no sentence in the retrieved passages matches the question", {})
        answer = " ".join(tool_text + [s for _, s, _ in chosen])
        cites, seen_c = [], set()
        for c in calls:
            if c["tool"] == "csv_lookup":
                cites.append({"source": c["result"]["file"], "chunk": "csv_lookup", "quote": tool_text[0][:200]})
                seen_c.add(c["result"]["file"])
        for _, s, h in chosen:
            cites.append({"source": h.chunk.doc_id, "chunk": h.chunk.id, "quote": s[:200]})
        return {"answer": answer, "citations": cites, "refused": False, "refusal_reason": None,
                "confidence": round(min(1.0, best), 3)}

    def _llm_answer(self, q, hits, tool_text, calls, trace) -> dict | None:
        P = self.d["policies"]
        ctx = "\n\n".join(f"<passage id=\"{h.chunk.id}\" source=\"{h.chunk.doc_id}\">\n{h.chunk.text}\n</passage>"
                          for h in hits)
        tools = "\n".join(tool_text) or "(none)"
        prompt = (f"CONTEXT:\n{ctx}\n\nTOOL RESULTS:\n{tools}\n\nQUESTION: {q}\n\n"
                  "Return ONLY the JSON object.")
        raw = None
        for attempt in range(2):
            raw = self.llm.complete(prompt, system=self.d["system_prompt"], stage="agent.answer", json_mode=True)
            obj = extract_json(raw)
            err = self._contract_errors(obj)
            if not err:
                break
            prompt += f"\n\nYour previous reply was invalid ({err}). Return a valid JSON object."
            obj = None
        if obj is None:
            trace["engine"] = "llm-invalid"
            return None
        trace["engine"] = "llm"
        valid_src = {h.chunk.doc_id for h in hits} | {c["result"].get("file") for c in calls if c["tool"] == "csv_lookup"}
        valid_src.discard(None)
        tool_names = {c["tool"] for c in calls}
        obj["citations"] = [c for c in obj.get("citations", []) if isinstance(c, dict) and
                            (c.get("source") in valid_src or c.get("source") in tool_names)]
        if obj.get("refused"):
            obj["answer"] = obj.get("answer") or P["refusal_message"]
            return obj
        if P.get("strict_grounding"):
            ctx_nums = numbers_in(trace["context"])
            kept, dropped = [], []
            for s in split_sentences(obj["answer"]):
                (kept if numbers_in(s).issubset(ctx_nums) else dropped).append(s)
            if dropped:
                trace["grounding_dropped"] = dropped
                obj["answer"] = " ".join(kept)
            if not obj["answer"].strip():
                return None
        if P.get("require_citations") and not obj["citations"] and hits:
            obj["citations"] = [{"source": hits[0].chunk.doc_id, "chunk": hits[0].chunk.id,
                                 "quote": "(auto-attached: model omitted citation)"}]
            trace["citation_autofilled"] = True
        return obj

    def _contract_errors(self, obj) -> str | None:
        if not isinstance(obj, dict):
            return "not a JSON object"
        try:
            import jsonschema
            schema = {k: v for k, v in self.d["output_contract"].items() if k != "rules"}
            jsonschema.validate(obj, schema)
        except Exception as e:
            return str(e).split("\n")[0][:200]
        return None


def chat_cli(definition_path: str, llm: LLM | None = None, show_trace: bool = False):
    agent = Agent.load(definition_path, llm)
    d = agent.d
    print(f"ForgeAI chat runner — agent '{d['name']}' ({len(agent.docs)} docs, tools: "
          f"{[t['name'] for t in d['tools']] or 'none'}). Type 'exit' to quit, ':trace' to toggle trace.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("exit", "quit"):
            break
        if q == ":trace":
            show_trace = not show_trace
            continue
        r = agent.answer(q)
        print(f"\nagent> {r['answer']}")
        if r.get("citations"):
            print("  sources: " + ", ".join(dict.fromkeys(c["source"] for c in r["citations"])))
        if r.get("tool_calls"):
            print("  tools: " + ", ".join(f"{c['tool']}({c['args']})" for c in r["tool_calls"]))
        if show_trace:
            print(json.dumps({k: v for k, v in r["trace"].items() if k != "context"}, indent=1))
