"""Stage 3: agent generator -> declarative agent definition (JSON)."""
from __future__ import annotations

import copy
import datetime as dt
import re
import statistics

from .docs import Document
from .llm import LLM
from .text import content_tokens, normalize_text
from .tools import REGISTRY, select_tools

FORGE_VERSION = "1.0"

OUTPUT_CONTRACT = {
    "type": "object",
    "required": ["answer", "citations", "refused"],
    "additionalProperties": True,
    "properties": {
        "answer": {"type": "string", "minLength": 1},
        "citations": {"type": "array", "items": {
            "type": "object", "required": ["source"],
            "properties": {"source": {"type": "string"}, "chunk": {"type": "string"}, "quote": {"type": "string"}}}},
        "refused": {"type": "boolean"},
        "refusal_reason": {"type": ["string", "null"]},
        "tool_calls": {"type": "array"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "rules": [
        "If refused is false, citations must list at least one document id or tool that supports the answer.",
        "Every number in the answer must appear in the retrieved context or a tool result.",
        "If refused is true, answer contains the refusal message and citations may be empty.",
    ],
}

# What the prompt writer sees: an example reply, not the raw schema (models given the schema tend to echo it back).
CONTRACT_EXAMPLE = ('{"answer": "...", "citations": [{"source": "<document id>", "quote": "..."}], "refused": false, '
                    '"refusal_reason": null, "tool_calls": [], "confidence": 0.9}\n'
                    + "\n".join("- " + r for r in OUTPUT_CONTRACT["rules"]))

MANDATORY_CLAUSES = {
    "grounding": "Answer ONLY from the CONTEXT passages and TOOL RESULTS supplied with each question. Never use outside knowledge.",
    "refusal": "If the context does not contain the answer, or the request is out of scope, set \"refused\": true and give the refusal message.",
    "citations": "List every document you used in \"citations\" (source = document id).",
    "json": "Reply with a single JSON object that follows the output contract.",
}


def retrieval_params(docs: list[Document]) -> dict:
    sec_lens = [len(b.split()) for d in docs for _, b in d.sections]
    has_sections = len(sec_lens) >= 3
    med = statistics.median(sec_lens) if sec_lens else 150
    size = int(max(80, min(220, med * 1.1)))
    return {
        "chunk_strategy": "section" if has_sections else "fixed",
        "chunk_size": size,
        "chunk_overlap": int(size * 0.25),
        "csv_rows_per_chunk": 1,
        "top_k": 5 if len(docs) > 3 else 4,
        "hybrid_alpha": 0.6,
        "min_coverage": 0.5,
        "query_expansions": {},
        "oov_guard": False,
        "rationale": f"median section length {med:.0f} words over {len(sec_lens)} sections -> "
                     f"{'section-aware' if has_sections else 'fixed-window'} chunks of ~{size} words, 25% overlap",
    }


def refusal_rules(req: dict) -> list[dict]:
    rules = []
    for u in req.get("unsupported_requests", []):
        if u["status"] != "unsupported":
            continue
        terms = content_tokens(u["topic"])
        if 1 <= len(terms) <= 4:
            r = {"topic": u["topic"], "all_terms": terms, "origin": "groundability guard"}
            m = re.search(r"[\w.+-]+@[\w-]+\.[\w.]*\w", u.get("action", ""))
            if m:
                r["message"] = f"{u['topic'].capitalize()} is not covered by the documents I have. Please contact {m.group(0)}."
            rules.append(r)
    for t in req.get("must_refuse_topics", []):
        terms = content_tokens(t)
        if 2 <= len(terms) <= 3 and not t.startswith("requests unrelated") and \
                not any(r["topic"] == t for r in rules):
            rules.append({"topic": t, "all_terms": terms, "origin": "brief / requester"})
    return rules


def build_system_prompt(req: dict, tools: list[dict], policies: dict) -> str:
    refuse = "; ".join(req["must_refuse_topics"][:12])
    L = [f"You are {req['agent_name'].replace('_', ' ')}, an assistant for {req['audience']}.",
         req["scope"], f"Tone: {req['tone']}.", "", "Rules:",
         "1. " + MANDATORY_CLAUSES["grounding"],
         "2. " + MANDATORY_CLAUSES["refusal"] + f" Refusal message: \"{policies['refusal_message']}\"",
         f"3. Always refuse: {refuse}.",
         "4. " + MANDATORY_CLAUSES["citations"],
         "5. Quote numbers, amounts, dates, limits and names exactly as written in the context; never round or convert them."
         ]
    n = 6
    if policies.get("max_sentences"):
        L.append(f"{n}. Lead with the direct answer. Use at most {policies['max_sentences']} sentences."); n += 1
    if policies.get("multi_source"):
        L.append(f"{n}. When the question spans several documents, answer each part and cite each document."); n += 1
    for extra in policies.get("prompt_patches", []):
        L.append(f"{n}. {extra}"); n += 1
    if tools:
        L += ["", "Tools available (call only when needed):"]
        for t in tools:
            L.append(f"- {t['name']}: {REGISTRY[t['name']].description}")
    else:
        L += ["", "You have no tools. Do not claim to look anything up beyond the context."]
    L += ["", MANDATORY_CLAUSES["json"] + " Fields: answer, citations[{source, chunk, quote}], refused, "
          "refusal_reason, tool_calls, confidence."]
    return "\n".join(L)


def validate_prompt(prompt: str, tools: list[dict]) -> list[str]:
    issues = []
    low = prompt.lower()
    if "refus" not in low:
        issues.append("missing refusal instruction")
    if "citation" not in low and "cite" not in low:
        issues.append("missing citation instruction")
    if "json" not in low:
        issues.append("missing output-contract instruction")
    if "only" not in low and "outside knowledge" not in low:
        issues.append("missing grounding instruction")
    attached = {t["name"] for t in tools}
    for name in REGISTRY:
        if name not in attached and re.search(rf"\b{name}\b", prompt):
            issues.append(f"mentions unattached tool {name}")
    if len(prompt.split()) > 700:
        issues.append("prompt too long for a small model (>700 words)")
    return issues


def repair_prompt(prompt: str, tools: list[dict]) -> str:
    attached = {t["name"] for t in tools}
    for name in REGISTRY:
        if name not in attached:
            prompt = "\n".join(l for l in prompt.splitlines() if not re.search(rf"\b{name}\b", l))
    issues = validate_prompt(prompt, tools)
    add = []
    if "missing grounding instruction" in issues:
        add.append(MANDATORY_CLAUSES["grounding"])
    if "missing refusal instruction" in issues:
        add.append(MANDATORY_CLAUSES["refusal"])
    if "missing citation instruction" in issues:
        add.append(MANDATORY_CLAUSES["citations"])
    if "missing output-contract instruction" in issues:
        add.append(MANDATORY_CLAUSES["json"])
    if add:
        prompt += "\n\nNon-negotiable rules:\n" + "\n".join(f"- {a}" for a in add)
    return prompt


def generate_definition(req: dict, docs: list[Document], llm: LLM, agent_llm_desc: dict, log) -> dict:
    vote = None
    if llm.available():
        res = llm.json_call("tool_vote", {"brief": req["brief"], "requirements": {k: req[k] for k in (
            "scope", "must_answer_topics", "clarifications", "tool_topics")}, "tools": {
            k: v.description for k, v in REGISTRY.items()}}, stage="generator.tools",
            validate=lambda o: None if isinstance(o, dict) and isinstance(o.get("tools"), list) and all(
                t in REGISTRY for t in o["tools"]) else "need {\"tools\": [names from registry], \"why\": str}")
        vote = res["tools"] if res else None
    tools, rejected = select_tools(req["brief"], req, docs, vote)
    if vote is not None:
        for t in tools:
            if not t["llm_vote"]:
                t["reason"] += " (LLM did not vote for it; evidence gate overruled)"
        for r in rejected:
            if r["llm_vote"]:
                r["reason"] += " (LLM voted for it but no evidence in brief -> rejected)"
    log("generator", f"tools attached: {[t['name'] for t in tools]}; rejected: {[r['name'] for r in rejected]}")

    policies = {
        "require_citations": True,
        "strict_grounding": True,
        "max_sentences": 3,
        "multi_source": False,
        "refusal_message": "I can't find that in the documents I have. Please contact "
                           + re.sub(r"^The\b", "the", req['escalation'].rstrip(".")) + ".",
        "refusal_rules": refusal_rules(req),
        "prompt_patches": [],
    }
    definition = {
        "forgeai_version": FORGE_VERSION,
        "name": req["agent_name"],
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "description": req["scope"],
        "audience": req["audience"],
        "system_prompt": "",
        "knowledge": {"dir": "knowledge", "documents": [
            {"id": d.id, "title": d.title, "kind": d.kind, "sha256": d.sha256} for d in docs]},
        "retrieval": retrieval_params(docs),
        "tools": tools,
        "tools_rejected": rejected,
        "policies": policies,
        "output_contract": OUTPUT_CONTRACT,
        "runtime_model": agent_llm_desc,
        "provenance": {"system_prompt": "template"},
    }
    definition["system_prompt"] = build_system_prompt(req, tools, policies)

    if llm.available():
        res = llm.json_call("system_prompt_writer", {"requirements": {k: req[k] for k in (
            "scope", "audience", "tone", "escalation", "must_refuse_topics", "unsupported_requests")},
            "tools": [{"name": t["name"], "description": REGISTRY[t["name"]].description} for t in tools],
            "refusal_message": policies["refusal_message"], "contract": CONTRACT_EXAMPLE},
            stage="generator.prompt",
            validate=lambda o: None if isinstance(o, dict) and isinstance(o.get("system_prompt"), str) and
            len(o["system_prompt"]) > 200 else "need {\"system_prompt\": str (>200 chars)}")
        if res:
            p = res["system_prompt"]
            issues = validate_prompt(p, tools)
            if issues:
                log("generator", f"LLM prompt had issues {issues}; repaired deterministically")
                p = repair_prompt(p, tools)
            definition["llm_system_prompt_candidate"] = p
            definition["provenance"]["llm_prompt_issues"] = issues
    issues = validate_prompt(definition["system_prompt"], tools)
    assert not issues, issues
    return definition


def variants(definition: dict, req: dict) -> list[tuple[str, dict]]:
    """Prompt tournament candidates (stretch goal)."""
    out = []
    base = copy.deepcopy(definition)
    out.append(("balanced", base))
    strict = copy.deepcopy(definition)
    strict["policies"]["max_sentences"] = 2
    strict["retrieval"]["min_coverage"] = round(definition["retrieval"]["min_coverage"] + 0.1, 2)
    strict["retrieval"]["oov_guard"] = True
    strict["policies"]["prompt_patches"] = ["If you are not certain the context answers the question, refuse."]
    out.append(("strict", strict))
    thorough = copy.deepcopy(definition)
    thorough["policies"]["max_sentences"] = 5
    thorough["policies"]["multi_source"] = True
    thorough["retrieval"]["top_k"] = definition["retrieval"]["top_k"] + 2
    out.append(("thorough", thorough))
    for name, d in out:
        d["system_prompt"] = build_system_prompt(req, d["tools"], d["policies"])
        d["provenance"]["variant"] = name
    if definition.get("llm_system_prompt_candidate"):
        llmv = copy.deepcopy(definition)
        llmv["system_prompt"] = definition["llm_system_prompt_candidate"]
        llmv["provenance"]["variant"] = "llm-written"
        llmv["provenance"]["system_prompt"] = "llm"
        out.append(("llm-written", llmv))
    for _, d in out:
        d.pop("llm_system_prompt_candidate", None)
    return out
