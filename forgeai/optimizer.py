"""Stage 6: critic-optimizer loop.

run evals -> classify each DEV failure (retrieval_miss / prompt_defect /
hallucination / wrong_refusal) -> one targeted fix per category -> re-run ->
keep the change only if dev does not regress. Holdout cases are scored every
iteration but never used to pick fixes, so the holdout number is the honest one.
"""
from __future__ import annotations

import copy
import difflib
import json
from collections import Counter

from .judge import Judge, resolve_facts, scorecard
from .runtime import Agent
from .text import content_tokens, fact_present

CATEGORIES = ["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]


def run_eval(agent: Agent, cases: list[dict], judge: Judge) -> tuple[list[dict], dict]:
    results = []
    for c in cases:
        out = agent.answer(c["question"])
        jr = judge.judge(c, out)
        jr["trace"] = {k: v for k, v in out.get("trace", {}).items() if k != "context"}
        jr["tool_calls"] = out.get("tool_calls", [])
        jr["category"], jr["diagnosis"] = (None, None) if jr["pass"] else classify(c, out, jr, agent)
        results.append(jr)
    return results, scorecard(results)


def classify(case: dict, out: dict, jr: dict, agent: Agent) -> tuple[str, str]:
    retrieved_docs = {r["chunk"].split("#")[0] for r in out.get("trace", {}).get("retrieved", [])}
    exp = set(case.get("expected_sources", []))
    if case["should_refuse"]:
        return "wrong_refusal", "answered a question that must be refused (under-refusal)"
    if exp and not exp <= retrieved_docs and (jr["refused"] or not jr["checks"].get("correct")):
        missing = sorted(exp - retrieved_docs)
        return "retrieval_miss", f"expected source(s) {missing} not in top-{agent.d['retrieval']['top_k']}"
    if jr["refused"]:
        return "wrong_refusal", "refused an answerable question although the source was retrieved (over-refusal)"
    ch = jr["checks"]
    if ch.get("unsupported_numbers") or ch.get("unsupported_sentences"):
        return "hallucination", f"answer contains unsupported content: {ch.get('unsupported_numbers') or ch.get('unsupported_sentences')[:1]}"
    ctx = out.get("trace", {}).get("context", "")
    facts = resolve_facts(case)
    missing = [h["fact"] for h in ch.get("fact_hits", []) if not h["present"]]
    if missing and not all(fact_present(f, ctx) for f in missing):
        return "retrieval_miss", f"fact(s) {missing} are in the document but not in any retrieved chunk"
    if missing:
        return "prompt_defect", f"fact(s) {missing} were in the retrieved context but left out of the answer"
    if not ch.get("cited"):
        return "prompt_defect", "answer has no citation (contract violation)"
    if not ch.get("precise", True):
        return "prompt_defect", f"answer mixes in material from unrelated document(s) {ch.get('off_source_citations')}"
    return "prompt_defect", "answer failed checks for an unclassified reason"


# ------------------------------------------------------------------ fixes
def _calibrate_threshold(dev_results, agent):
    """Choose min_coverage that best separates answerable vs out-of-scope DEV cases."""
    ans, oos = [], []
    for r in dev_results:
        cov = max((x["coverage"] for x in r["trace"].get("retrieved", [])), default=0.0)
        if r["trace"].get("engine") == "refusal-rule":
            continue
        (oos if r["should_refuse"] else ans).append(cov)
    pts = sorted(set(ans + oos))
    cands = [0.15] + [round((x + y) / 2, 3) for x, y in zip(pts, pts[1:])] + [round(min(0.9, (pts[-1] if pts else 0.5) + 0.01), 3)]

    def score(t):
        return sum(a >= t for a in ans) + sum(o < t for o in oos)

    def margin(t):
        return min([abs(t - x) for x in pts] or [1.0])
    top = max(score(t) for t in cands)
    t = max((c for c in cands if score(c) == top), key=lambda c: (margin(c), -abs(c - agent.d["retrieval"]["min_coverage"])))
    t = round(t, 3)
    return max(0.15, min(0.9, t)), {"answerable_covs": sorted(ans), "oos_covs": sorted(oos)}


def propose_fix(category: str, failures: list[dict], cases_by_id: dict, agent: Agent, dev_results,
                tried: set | None = None) -> dict | None:
    """Ranked catalogue of targeted fixes for one failure category; returns the first not yet tried."""
    tried = tried or set()
    d = agent.d
    R, P = d["retrieval"], d["policies"]
    C = []
    if category == "retrieval_miss":
        vocab = set(agent.index.idf)
        oov = {t for f in failures for t in content_tokens(cases_by_id[f["id"]]["question"])
               if t not in vocab and len(t) >= 4 and difflib.get_close_matches(t, vocab, n=1, cutoff=0.8)}
        if oov and not R.get("fuzzy_vocab"):
            C.append({"path": "retrieval.fuzzy_vocab", "old": R.get("fuzzy_vocab", False), "new": True,
                      "why": f"query terms absent from corpus vocabulary but close to corpus words (typos/variants): {sorted(oov)[:6]}"})
        wide_hits = 0
        for f in failures:
            c = cases_by_id[f["id"]]
            hits = agent.index.search(c["question"], R["top_k"] * 3, R["hybrid_alpha"], R.get("query_expansions"))
            docs = [h.chunk.doc_id for h in hits]
            if set(c.get("expected_sources", [])) & set(docs[R["top_k"]:]):
                wide_hits += 1
        if wide_hits and R["top_k"] < 10:
            C.append({"path": "retrieval.top_k", "old": R["top_k"], "new": min(10, R["top_k"] + 2),
                      "why": f"{wide_hits}/{len(failures)} missed sources rank just below the top-k cut-off"})
        if R["chunk_size"] < 300:
            C.append({"path": "retrieval.chunk_size", "old": R["chunk_size"], "new": int(R["chunk_size"] * 1.4),
                      "extra": {"retrieval.chunk_overlap": int(R["chunk_size"] * 1.4 * 0.3)},
                      "why": "facts separated from their context by chunk boundaries; larger chunks keep them together"})
        if R["hybrid_alpha"] > 0.3:
            C.append({"path": "retrieval.hybrid_alpha", "old": R["hybrid_alpha"], "new": round(R["hybrid_alpha"] - 0.2, 2),
                      "why": "BM25 term matching misses reworded questions; shift weight to TF-IDF bigram cosine"})
    elif category == "wrong_refusal":
        under = [f for f in failures if f["should_refuse"]]
        over = [f for f in failures if not f["should_refuse"]]
        vocab = set(agent.index.idf)
        oov = {t for f in over for t in content_tokens(cases_by_id[f["id"]]["question"])
               if t not in vocab and len(t) >= 4 and difflib.get_close_matches(t, vocab, n=1, cutoff=0.8)}
        if oov and not R.get("fuzzy_vocab"):
            C.append({"path": "retrieval.fuzzy_vocab", "old": False, "new": True,
                      "why": f"answerable questions refused because misspelt terms {sorted(oov)[:6]} miss the corpus "
                             "vocabulary and depress coverage; map them to the closest corpus words"})
        gap_cases = [f for f in under if cases_by_id[f["id"]].get("generator") == "guard-flagged gap"]
        if gap_cases:
            terms = []
            for f in gap_cases:
                q = cases_by_id[f["id"]]["question"]
                topic = q.replace("What are the rules on ", "").replace(" and how do they apply to me?", "").rstrip("?")
                terms.append({"topic": topic, "all_terms": content_tokens(topic)[:3], "origin": "optimizer (guard gap answered)"})
            C.append({"path": "policies.refusal_rules", "old": P["refusal_rules"], "new": P["refusal_rules"] + terms,
                      "why": "agent answered topics the groundability guard flagged as unsupported; add explicit refusal rules"})
        t, dist = _calibrate_threshold([r for r in dev_results if r["split"] == "dev"], agent)
        if abs(t - R["min_coverage"]) >= 0.01:
            C.append({"path": "retrieval.min_coverage", "old": R["min_coverage"], "new": t,
                      "why": f"{len(over)} over-refusal(s) / {len(under)} under-refusal(s): answerability threshold "
                             f"re-calibrated on the dev coverage distribution to best separate answerable from out-of-scope",
                      "evidence": dist})
        if under and not R.get("oov_guard"):
            C.append({"path": "retrieval.oov_guard", "old": False, "new": True,
                      "why": "out-of-scope questions answered because they share a few words (names, places) with the "
                             "documents; refuse when a third or more of the question's terms never occur in the corpus"})
        if under:
            patch = "Refuse any request that is not clearly about the documents' subject, even if some words overlap."
            if patch not in P["prompt_patches"]:
                C.append({"path": "policies.prompt_patches", "old": P["prompt_patches"], "new": P["prompt_patches"] + [patch],
                          "why": "under-refusals not separable by retrieval coverage; add explicit scope instruction"})
            if R["min_coverage"] < 0.85:
                C.append({"path": "retrieval.min_coverage", "old": R["min_coverage"], "new": round(R["min_coverage"] + 0.05, 2),
                          "why": "nudge the answerability gate up to refuse loosely-related questions"})
        if over and R["min_coverage"] > 0.2:
            C.append({"path": "retrieval.min_coverage", "old": R["min_coverage"], "new": round(R["min_coverage"] - 0.05, 2),
                      "why": "nudge the answerability gate down to admit answerable questions phrased differently"})
    elif category == "hallucination":
        if P.get("max_sentences", 3) > 2:
            C.append({"path": "policies.max_sentences", "old": P["max_sentences"], "new": P["max_sentences"] - 1,
                      "extra": {"policies.prompt_patches": P["prompt_patches"] + [
                          "Never state a number, date or name that does not appear in the context or tool results."]},
                      "why": "unsupported content appears in trailing sentences; shorten answers and forbid ungrounded values"})
        if not P.get("strict_grounding"):
            C.append({"path": "policies.strict_grounding", "old": False, "new": True,
                      "why": "enable runtime removal of sentences with ungrounded numbers"})
    elif category == "prompt_defect":
        vocab = set(agent.index.idf)
        oov = {t for f in failures for t in content_tokens(cases_by_id[f["id"]]["question"])
               if t not in vocab and len(t) >= 4 and difflib.get_close_matches(t, vocab, n=1, cutoff=0.8)}
        if oov and not R.get("fuzzy_vocab"):
            C.append({"path": "retrieval.fuzzy_vocab", "old": False, "new": True,
                      "why": f"misspelt/variant query terms {sorted(oov)[:6]} steer sentence selection to the wrong passage"})
        imprecise = [f for f in failures if not f["checks"].get("precise", True)]
        if imprecise and P.get("multi_source") and len(imprecise) >= len([f for f in failures if f["type"] == "cross_doc"]):
            C.append({"path": "policies.multi_source", "old": True, "new": False,
                      "why": f"{len(imprecise)} single-document question(s) padded with other documents' rules"})
        if imprecise and P.get("max_sentences", 3) > 2:
            C.append({"path": "policies.max_sentences", "old": P["max_sentences"], "new": P["max_sentences"] - 1,
                      "why": f"{len(imprecise)} answer(s) padded with off-topic sentences; shorten answers"})
        cross = [f for f in failures if f["type"] == "cross_doc"]
        if cross and not P.get("multi_source"):
            C.append({"path": "policies.multi_source", "old": False, "new": True,
                      "why": f"{len(cross)} two-document question(s) answered from one document only"})
        if P.get("max_sentences", 3) < 6:
            C.append({"path": "policies.max_sentences", "old": P["max_sentences"], "new": P["max_sentences"] + 1,
                      "extra": {"policies.prompt_patches": P["prompt_patches"] + [
                          "Include every number, limit and condition from the context that bears on the question."]},
                      "why": "relevant facts were retrieved but cut from the answer; allow one more sentence and require completeness"})
        patch = ("First find the passage sentence that answers the exact question asked, then quote its number or "
                 "name verbatim; do not summarise neighbouring rules instead.")
        if patch not in P["prompt_patches"]:
            C.append({"path": "policies.prompt_patches", "old": P["prompt_patches"], "new": P["prompt_patches"] + [patch],
                      "why": "the answer paraphrased a neighbouring rule instead of the one asked about (prompt-only fix; "
                             "has no effect on the extractive offline engine)"})
    for fx in C:
        key = (fx["path"], json.dumps(fx["new"], sort_keys=True, default=str))
        if key not in tried:
            fx["key"] = key
            return fx
    return None


def _set(d: dict, path: str, value):
    cur = d
    parts = path.split(".")
    for p in parts[:-1]:
        cur = cur[p]
    cur[parts[-1]] = value


def apply_fix(definition: dict, fix: dict) -> dict:
    nd = copy.deepcopy(definition)
    _set(nd, fix["path"], fix["new"])
    for p, v in (fix.get("extra") or {}).items():
        _set(nd, p, v)
    if "prompt_patches" in fix["path"] or any("prompt_patches" in p for p in (fix.get("extra") or {})):
        new_patches = [x for x in nd["policies"]["prompt_patches"] if x not in definition["policies"]["prompt_patches"]]
        for patch in new_patches:  # targeted edit: append, never regenerate
            nd["system_prompt"] = nd["system_prompt"].rstrip() + f"\n- {patch}"
    if fix["path"] == "policies.max_sentences":
        import re
        nd["system_prompt"] = re.sub(r"Use at most \d+ sentences", f"Use at most {fix['new']} sentences", nd["system_prompt"])
    if fix["path"] == "policies.multi_source" and fix["new"]:
        nd["system_prompt"] = nd["system_prompt"].rstrip() + "\n- When the question spans several documents, answer each part and cite each document."
    return nd


def optimize(definition: dict, base_dir, cases: list[dict], judge: Judge, llm, budget, max_iter: int = 3,
             min_gain: float = 0.0, log=lambda *a: None) -> dict:
    cases_by_id = {c["id"]: c for c in cases}
    agent = Agent(definition, base_dir, llm)
    results, sc = run_eval(agent, cases, judge)
    history = [{"iteration": 0, "label": "baseline", "scorecard": sc, "changes": [],
                "failures": Counter(r["category"] for r in results if not r["pass"])}]
    best_def, best_res, best_sc = copy.deepcopy(definition), results, sc
    tried: set = set()
    log("optimizer", f"baseline dev={sc['dev_pass_rate']} holdout={sc['holdout_pass_rate']} all={sc['pass_rate']}")
    for it in range(1, max_iter + 1):
        dev_fail = [r for r in best_res if r["split"] == "dev" and not r["pass"]]
        if not dev_fail:
            log("optimizer", "no dev failures left; stopping")
            break
        if budget.exhausted():
            history.append({"iteration": it, "label": "stopped: budget exhausted", "changes": []})
            break
        by_cat = {}
        for r in dev_fail:
            by_cat.setdefault(r["category"], []).append(r)
        # one candidate fix per failing category, each evaluated SEPARATELY (ablation); keep the single best
        trials, no_fix = [], []
        for cat in sorted(by_cat, key=lambda c: -len(by_cat[c])):
            fix = propose_fix(cat, by_cat[cat], cases_by_id, Agent(best_def, base_dir, llm), best_res, tried)
            if not fix:
                no_fix.append({"category": cat, "change": None, "why": "no further targeted fix available in catalogue",
                               "addressed": [r["id"] for r in by_cat[cat]]})
                continue
            tried.add(fix["key"])
            if budget.exhausted() and trials:
                break
            cand = apply_fix(best_def, fix)
            res_c, sc_c = run_eval(Agent(cand, base_dir, llm), cases, judge)
            trials.append({"category": cat, "fix": fix, "def": cand, "res": res_c, "sc": sc_c,
                           "addressed": [r["id"] for r in by_cat[cat]]})
        if not trials:
            history.append({"iteration": it, "label": "no applicable fix; stopping", "changes": no_fix,
                            "scorecard": best_sc, "failures": Counter(r["category"] for r in best_res if not r["pass"])})
            break
        trials.sort(key=lambda t: (-(t["sc"]["dev_pass_rate"] or 0), -len(by_cat[t["category"]])))
        win = trials[0]
        new_res, new_sc, cand = win["res"], win["sc"], win["def"]
        before = {r["id"]: r["pass"] for r in best_res}
        flips = {"fixed": [r["id"] for r in new_res if r["pass"] and not before[r["id"]]],
                 "broken": [r["id"] for r in new_res if not r["pass"] and before[r["id"]]]}
        gain = (new_sc["dev_pass_rate"] or 0) - (best_sc["dev_pass_rate"] or 0)
        kept = gain > 0
        fx = win["fix"]
        changes = [{"category": win["category"], "change": {k: fx[k] for k in ("path", "old", "new")} |
                    ({"extra": fx["extra"]} if fx.get("extra") else {}), "why": fx["why"], "addressed": win["addressed"],
                    **({"evidence": fx["evidence"]} if fx.get("evidence") else {})}]
        entry = {"iteration": it, "label": "kept" if kept else ("reverted (no dev improvement)" if gain == 0 else
                                                                "reverted (dev regressed)"), "changes": changes,
                 "candidates_tried": [{"category": t["category"], "path": t["fix"]["path"], "new": t["fix"]["new"]
                                       if not isinstance(t["fix"]["new"], list) else f"+{len(t['fix']['new']) - len(t['fix']['old'])} item(s)",
                                       "dev_pass_rate": t["sc"]["dev_pass_rate"]} for t in trials],
                 "no_fix_available": no_fix,
                 "score_before": {k: best_sc[k] for k in ("dev_pass_rate", "holdout_pass_rate", "pass_rate")},
                 "score_after": {k: new_sc[k] for k in ("dev_pass_rate", "holdout_pass_rate", "pass_rate")},
                 "flips": flips, "scorecard": new_sc,
                 "failures": Counter(r["category"] for r in new_res if not r["pass"]),
                 "budget": budget.snapshot()}
        history.append(entry)
        log("optimizer", f"iter {it}: tried {[(t['fix']['path'], t['sc']['dev_pass_rate']) for t in trials]} -> "
                         f"{fx['path']} dev {best_sc['dev_pass_rate']}->{new_sc['dev_pass_rate']} holdout "
                         f"{best_sc['holdout_pass_rate']}->{new_sc['holdout_pass_rate']} ({entry['label']})")
        if kept:
            best_def, best_res, best_sc = cand, new_res, new_sc
        if kept and gain <= min_gain and min_gain > 0:
            history.append({"iteration": it, "label": f"early stop: dev gain {gain:+.3f} <= min_gain {min_gain}",
                            "changes": []})
            break
    for h in history:
        if isinstance(h.get("failures"), Counter):
            h["failures"] = dict(h["failures"])
    return {"definition": best_def, "results": best_res, "scorecard": best_sc, "history": history}
