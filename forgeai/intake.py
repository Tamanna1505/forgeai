"""Stage 1+2: intake interview and groundability guard."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .docs import Document, chunk_documents, profile
from .llm import LLM
from .retrieval import Index
from .text import content_tokens, normalize_text, slug
from .tools import REGISTRY

TONE_WORDS = ["friendly", "formal", "concise", "warm", "professional", "casual", "plain", "brief", "detailed",
              "empathetic", "neutral", "technical", "simple"]

GATE_SUPPORTED = 0.6
GATE_PARTIAL = 0.4


# ----------------------------------------------------------------- brief parsing
def _clean_phrase(p: str) -> str:
    p = re.sub(r"\s+", " ", p).strip(" .,:;()'\"-")
    for _ in range(4):
        p = re.sub(r"^(the|a|an|our|any|all|their|its|also|and|plus|as well as|questions? (about|on)|things like|"
                   r"stuff like|topics like|advise on|advice on|explain|tell (?:them|us|me)|calculate|look up|"
                   r"give|provide|answer questions (?:about|on)|help with)\s+", "", p, flags=re.I)
    p = re.sub(r"\s+for\s+(?:all\s+|our\s+|the\s+)?(?:[a-z\-]+\s+){0,2}(?:employees|staff|users|team|people|"
               r"customers|members|colleagues)$", "", p, flags=re.I)  # trailing audience
    p = re.sub(r"\s+(questions?|queries|issues|matters|topics)$", "", p, flags=re.I)
    return p.strip()


def parse_brief(brief: str) -> dict:
    b = " " + re.sub(r"\s+", " ", brief) + " "
    main = None
    m0 = re.search(r"\b(?:an?|our|the)\s+([A-Za-z][\w\- ]{1,40}?)\s+(?:assistant|agent|bot|chatbot|helper|copilot)\b", b, re.I)
    m = re.search(r"\b(?:answers?|handles?|helps? (?:with|staff with|people with)|supports?|explains?|"
                  r"assists? (?:with)?|deals? with|covers?)\s+(.+?)(?=\s+for\s|\s+to\s|\s+from\s|[.,;]|$)", b, re.I)
    if m0 and _clean_phrase(m0.group(1)):
        main = _clean_phrase(m0.group(1))
    elif m:
        main = _clean_phrase(m.group(1))
    topics = []
    for m in re.finditer(r"\b(?:about|regarding|including|such as|like|covering|e\.g\.|for example|especially|"
                         r"particularly|also|as well as|plus)\b\s*(.+?)(?=[.;!?]|$|\s+but\s)", b, re.I):
        seg = m.group(1)
        if re.match(r"^\s*(a|an)\s+(assistant|agent|bot)\b", seg, re.I):
            continue
        for part in re.split(r",|\band\b|\bor\b|/", seg):
            p = _clean_phrase(part)
            n = len(content_tokens(p))
            if 1 <= n <= 6 and len(p) < 60:
                topics.append(p)
    refuse = []
    for m in re.finditer(r"\b(?:should not|must not|shouldn't|mustn't|do not|don't|never|must never|not to)\s+"
                         r"(?:answer|give|provide|discuss|handle|offer|comment on|advise on|talk about|share)\s+"
                         r"(.+?)(?=[.;!?]|$)", b, re.I):
        for part in re.split(r",|\band\b|\bor\b", m.group(1)):
            p = _clean_phrase(part)
            if p:
                refuse.append(p)
    aud = None
    m = re.search(r"\bfor\s+(?:our\s+|the\s+|all\s+|use by\s+)?([a-z][\w\- ]{2,40}?)(?=[.,;]|\s+(?:who|that|to|in|at|so|and|with|on)\b|$)",
                  b, re.I)
    if m:
        aud = m.group(1).strip()
        if re.search(r"\b(questions?|queries|issues|requests|support|help)\b", aud, re.I):
            main = main or _clean_phrase(re.split(r"\b(?:questions?|queries|issues|requests)\b", aud)[0])
            aud = None
    tone = [w for w in TONE_WORDS if re.search(rf"\b{w}\b", b, re.I)]
    contact = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+|\b(?:contact|escalate to|refer (?:them )?to)\s+([^.,;]+)", b, re.I)
    # de-dup topics, drop those identical to main
    seen, uniq = set(), []
    for t in topics:
        k = normalize_text(t)
        if k and k not in seen and k != normalize_text(main or ""):
            seen.add(k)
            uniq.append(t)
    return {"main_subject": main, "topics": uniq, "refuse": refuse, "audience": aud, "tone": tone,
            "contact": contact.group(0).rstrip(".,;") if contact else None}


def _tool_for_topic(topic: str) -> str | None:
    nt = " " + normalize_text(topic) + " "
    for name, spec in REGISTRY.items():
        if spec.needs_csv:
            continue
        for s in spec.brief_signals:
            if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", nt):
                return name
    return None


# ------------------------------------------------------------ groundability guard
def groundability(topics: list[str], index: Index, llm: LLM | None = None) -> list[dict]:
    out = []
    for t in topics:
        tool = _tool_for_topic(t)
        hits = index.search(t, top_k=3)
        best = max((h.coverage for h in hits), default=0.0)
        ev = [{"chunk": h.chunk.id, "coverage": h.coverage, "snippet": h.chunk.text[:160]} for h in hits[:2]]
        status = "supported" if best >= GATE_SUPPORTED else ("partial" if best >= GATE_PARTIAL else "unsupported")
        second = None
        if status == "partial" and llm is not None and llm.available() and hits:
            res = llm.json_call("groundability_check", {"topic": t, "passages": "\n---\n".join(
                h.chunk.display()[:800] for h in hits[:3])}, stage="intake.groundability",
                validate=lambda o: None if isinstance(o, dict) and o.get("verdict") in ("yes", "no", "partial") else
                "need {\"verdict\": yes|no|partial, \"reason\": str}")
            if res:
                second = res
                status = {"yes": "supported", "no": "unsupported"}.get(res["verdict"], "partial")
        if status != "supported" and tool:
            status = "tool"
        out.append({"topic": t, "status": status, "coverage": round(best, 3), "evidence": ev,
                    "tool": tool, "llm_second_opinion": second})
    return out


# ----------------------------------------------------------------- interviewing
class Interviewer:
    """mode: interactive | file | unattended"""

    def __init__(self, mode: str = "unattended", answers: dict | None = None, out=sys.stdout):
        self.mode, self.answers, self.out = mode, answers or {}, out

    def ask(self, qid: str, question: str, default: str) -> tuple[str, str]:
        if self.mode == "file" and qid in self.answers:
            return str(self.answers[qid]), "requester (answers file)"
        if self.mode == "interactive":
            print(f"\n[ForgeAI] {question}\n  (enter = accept default: {default})", file=self.out)
            try:
                a = input("  > ").strip()
            except EOFError:
                a = ""
            if not sys.stdin.isatty():
                print(a or "(default)", file=self.out)  # make piped dialogues readable in transcripts
            return (a, "requester") if a else (default, "requester accepted default")
        return default, "default assumption (unattended)"


def heuristic_questions(parsed: dict, ground: list[dict], prof: dict, docs: list[Document]) -> list[dict]:
    qs = []
    unsup = [g["topic"] for g in ground if g["status"] in ("unsupported", "partial")]
    contact = parsed.get("contact") or "the responsible team"
    if unsup:
        qs.append({"id": "unsupported", "q": "The documents do not (fully) cover: " + "; ".join(unsup) +
                   ". How should the agent handle questions on these?",
                   "default": f"Refuse politely, say the documents do not cover it, and refer the user to {contact}."})
    csvs = [d.id for d in docs if d.table]
    if csvs:
        qs.append({"id": "table_use", "q": f"The folder contains tabular data ({', '.join(csvs)}). Should the agent "
                   "look up exact values in it (and do arithmetic such as totals) rather than paraphrasing?",
                   "default": "Yes - look up exact values in the table; calculate totals when asked."})
    if not parsed.get("audience"):
        qs.append({"id": "audience", "q": "Who exactly will use this agent?",
                   "default": "Internal staff of the organisation that owns these documents."})
    if not parsed.get("contact"):
        qs.append({"id": "escalation", "q": "When the agent cannot answer, who should it refer people to?",
                   "default": "The team that owns these documents (e.g. the relevant department)."})
    if not parsed.get("tone"):
        qs.append({"id": "tone", "q": "What tone should answers have?",
                   "default": "Professional, concise and plain-English; answer first, then cite the source."})
    qs.append({"id": "refuse", "q": "Besides off-topic requests, is there anything the agent must always refuse?",
               "default": "Personal advice on individual cases, legal or medical advice, and anything about named "
                          "individuals."})
    return qs[:5]


def _validate_questions(o):
    if not isinstance(o, dict) or not isinstance(o.get("questions"), list):
        return "need {\"questions\": [{\"id\",\"q\",\"default\"}]}"
    for q in o["questions"]:
        if not isinstance(q, dict) or not all(isinstance(q.get(k), str) and q.get(k) for k in ("id", "q", "default")):
            return "each question needs non-empty string id, q, default"
    return None


def _validate_topics(o):
    if not isinstance(o, dict):
        return "need an object"
    for k in ("topics", "refuse"):
        if not isinstance(o.get(k, []), list) or not all(isinstance(x, str) for x in o.get(k, [])):
            return f"{k} must be a list of strings"
    return None


def run_intake(brief: str, docs: list[Document], llm: LLM, interviewer: Interviewer, log) -> dict:
    prof = profile(docs)
    parsed = parse_brief(brief)
    prov = {"brief_parse": "heuristic"}
    llm_topics = llm.json_call("intake_topics", {"brief": brief, "doc_profile": prof}, stage="intake.topics",
                               validate=_validate_topics)
    if llm_topics:
        prov["brief_parse"] = "llm+heuristic"
        brief_toks = set(content_tokens(brief))
        prov["llm_topics_rejected"] = []
        for t in llm_topics.get("topics", [])[:10]:
            tt = content_tokens(t)
            if not tt or sum(x in brief_toks for x in tt) / len(tt) < 0.6:
                prov["llm_topics_rejected"].append(t)  # model invented a topic the requester never asked for
                continue
            if normalize_text(t) not in {normalize_text(x) for x in parsed["topics"]}:
                parsed["topics"].append(_clean_phrase(t))
        if prov["llm_topics_rejected"]:
            log("intake", f"rejected LLM topics not present in brief: {prov['llm_topics_rejected']}")
        parsed["refuse"] = list(dict.fromkeys(parsed["refuse"] + [_clean_phrase(x) for x in llm_topics.get("refuse", [])]))
    index = Index(chunk_documents(docs))
    ground = groundability(parsed["topics"], index, llm)
    log("intake", f"brief topics: {parsed['topics']} | groundability: " +
        ", ".join(f"{g['topic']}={g['status']}({g['coverage']})" for g in ground))

    qs = heuristic_questions(parsed, ground, prof, docs)
    prov["questions"] = "heuristic"
    llm_q = llm.json_call("intake_questions", {"brief": brief, "doc_profile": prof, "groundability": ground,
                                                "heuristic_questions": qs}, stage="intake.questions",
                          validate=_validate_questions)
    if llm_q:
        # keep the guard's question if the model dropped it: the gap must always be raised
        ids = {q["id"] for q in llm_q["questions"]}
        merged = [q for q in qs if q["id"] == "unsupported" and "unsupported" not in ids] + llm_q["questions"]
        qs = merged[:5]
        prov["questions"] = "llm (guard question enforced)"
    clar = []
    for q in qs[:5]:
        a, src = interviewer.ask(q["id"], q["q"], q["default"])
        clar.append({"id": q["id"], "q": q["q"], "a": a, "source": src})
    ans = {c["id"]: c["a"] for c in clar}

    # must-answer topics: supported brief topics + document headings (deduped)
    must = []
    for g in ground:
        if g["status"] == "supported":
            must.append({"topic": g["topic"], "evidence": sorted({e["chunk"].split("#")[0] for e in g["evidence"]}),
                         "origin": "brief"})
    seen = {normalize_text(m["topic"]) for m in must}
    for d in docs:
        for h, body in d.sections:
            if h and normalize_text(h) not in seen and len(content_tokens(body)) >= 8 and len(must) < 24:
                seen.add(normalize_text(h))
                must.append({"topic": re.sub(r"^\d+(\.\d+)*\.?\s*", "", h), "evidence": [d.id], "origin": "document heading"})
        if d.table:
            must.append({"topic": f"lookups in {d.id} ({', '.join(d.table['columns'][:6])})", "evidence": [d.id],
                         "origin": "table"})
    unsupported = [{"topic": g["topic"], "coverage": g["coverage"], "status": g["status"],
                    "action": ans.get("unsupported", "refuse and redirect"),
                    "reason": "best matching passage covers only {:.0%} of the topic's terms".format(g["coverage"])}
                   for g in ground if g["status"] in ("unsupported", "partial")]
    refuse = list(dict.fromkeys(parsed["refuse"] + [u["topic"] for u in unsupported if u["status"] == "unsupported"]))
    extra = ans.get("refuse", "")
    for part in re.split(r",|;|\band\b", extra):
        p = _clean_phrase(part)
        if p and len(p) < 80 and not re.match(r"^(no|none|nothing)$", p, re.I):
            refuse.append(p)
    refuse.append("requests unrelated to the documents' subject (general knowledge, chit-chat, creative writing)")
    main = parsed["main_subject"] or (prof["documents"][0]["title"] if prof["documents"] else "the documents")
    name = slug(main, 30) + "_assistant"
    req = {
        "agent_name": name,
        "brief": brief.strip(),
        "scope": f"Answer questions about {main} using only the supplied documents: "
                 + ", ".join(d["title"] for d in prof["documents"]) + ".",
        "audience": ans.get("audience") or parsed["audience"] or "internal staff",
        "tone": ans.get("tone") or (", ".join(parsed["tone"]) if parsed["tone"] else "professional, concise"),
        "escalation": ans.get("escalation") or parsed.get("contact") or "the responsible team",
        "must_answer_topics": must,
        "must_refuse_topics": list(dict.fromkeys(refuse)),
        "refuse_from_brief": parsed["refuse"],
        "unsupported_requests": unsupported,
        "tool_topics": [{"topic": g["topic"], "tool": g["tool"]} for g in ground if g["status"] == "tool"],
        "clarifications": clar,
        "groundability": ground,
        "assumptions": [f"{c['id']}: {c['a']}" for c in clar if "default" in c["source"]],
        "document_profile": prof,
        "provenance": prov,
    }
    return req


def requirements_md(req: dict) -> str:
    L = [f"# Requirements: {req['agent_name']}", "", f"**Brief:** {req['brief']}", "",
         f"**Scope:** {req['scope']}", f"**Audience:** {req['audience']}", f"**Tone:** {req['tone']}",
         f"**Escalation:** {req['escalation']}", "", "## Must-answer topics"]
    L += [f"- {m['topic']}  _(evidence: {', '.join(m['evidence'])}; {m['origin']})_" for m in req["must_answer_topics"]]
    L += ["", "## Must-refuse topics"] + [f"- {t}" for t in req["must_refuse_topics"]]
    L += ["", "## Groundability guard"]
    if req["unsupported_requests"]:
        L.append("**The brief asks for things the documents cannot support:**")
        L += [f"- ⚠ `{u['topic']}` — {u['status']} ({u['reason']}). Action: {u['action']}" for u in req["unsupported_requests"]]
    else:
        L.append("All topics named in the brief are supported by the documents.")
    if req["tool_topics"]:
        L += [f"- `{t['topic']}` → served by tool `{t['tool']}`, not documents" for t in req["tool_topics"]]
    L += ["", "| topic | status | coverage |", "|---|---|---|"]
    L += [f"| {g['topic']} | {g['status']} | {g['coverage']} |" for g in req["groundability"]]
    L += ["", "## Clarifying interview"]
    for c in req["clarifications"]:
        L += [f"- **Q ({c['id']}):** {c['q']}", f"  - **A:** {c['a']}  _[{c['source']}]_"]
    if req["assumptions"]:
        L += ["", "## Assumptions made without requester input"] + [f"- {a}" for a in req["assumptions"]]
    return "\n".join(L) + "\n"


def human_checkpoint(req: dict, run_dir: Path) -> dict:
    """Stretch goal: requester approves or edits requirements before generation."""
    p = run_dir / "requirements.json"
    print("\n" + requirements_md(req))
    while True:
        try:
            a = input("[ForgeAI] Approve requirements? [a]pprove / [e]dit / [q]uit: ").strip().lower() or "a"
        except EOFError:
            a = "a"
        if a.startswith("a"):
            req["approval"] = "approved by requester"
            return req
        if a.startswith("q"):
            raise SystemExit("requester aborted at requirements checkpoint")
        if a.startswith("e"):
            p.write_text(json.dumps(req, indent=2))
            ed = os.environ.get("EDITOR")
            if ed:
                subprocess.call([ed, str(p)])
            else:
                input(f"Edit {p} in another window, save, then press enter...")
            try:
                new = json.loads(p.read_text())
                assert isinstance(new.get("must_refuse_topics"), list) and isinstance(new.get("must_answer_topics"), list)
                req = new
                req["approval"] = "edited and approved by requester"
                print(requirements_md(req))
            except Exception as e:
                print(f"edited file invalid ({e}); keeping previous version")
