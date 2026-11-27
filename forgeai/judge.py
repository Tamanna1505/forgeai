"""Stage 5: judge. Deterministic checks first; an optional LLM judge may only
*upgrade* a paraphrased non-numeric fact, and only after passing canary tests.

Known LLM-judge failure modes and the defence used here:
  position bias    -> every LLM verdict is asked twice with the two texts in
                      swapped order; both must agree, otherwise deterministic wins.
  verbosity bias   -> canary: a long, confident, padded answer with a wrong
                      number must be rejected or the judge is disabled; numbers
                      are never judged by the LLM at all.
  self-preference  -> the judge never sees which system wrote the answer, a
                      separate --judge-model is supported, and the report flags
                      when judge model == agent model.
"""
from __future__ import annotations

import datetime as dt
import re

from .llm import LLM
from .text import fact_present, numbers_in, overlap_ratio, split_sentences, tokens

REFUSAL_PAT = re.compile(r"can't find|cannot find|can not find|not (?:able|in a position) to|don't have (?:that|this|"
                         r"information)|outside (?:my|the) scope|not covered|unable to (?:help|answer)|i can't help", re.I)


def resolve_facts(case: dict) -> list[str]:
    facts = list(case.get("key_facts") or [])
    for d in case.get("dynamic_facts", []) or []:
        if d["kind"] == "date_offset":
            facts.append((dt.date.today() + dt.timedelta(days=d["days"])).isoformat())
    return facts


class Judge:
    def __init__(self, llm: LLM | None = None, agent_model: str | None = None):
        self.llm = llm if (llm is not None and llm.available()) else None
        self.canary = {"status": "not run (no LLM judge; deterministic only)"}
        self.position_disagreements = 0
        self.self_preference_risk = bool(self.llm and agent_model and self.llm.model == agent_model)

    # ---------------------------------------------------- llm judge with guards
    def _ask(self, fact: str, answer: str) -> bool | None:
        votes = self._votes(fact, answer)
        if votes is None:
            return None
        if votes[0] != votes[1]:
            self.position_disagreements += 1
            return None  # disagreement => position-sensitive => abstain
        return votes[0]

    def _votes(self, fact: str, answer: str):
        votes = []
        for order in (0, 1):
            v = {"first_label": "REFERENCE FACT" if order == 0 else "ANSWER",
                 "first": fact if order == 0 else answer,
                 "second_label": "ANSWER" if order == 0 else "REFERENCE FACT",
                 "second": answer if order == 0 else fact}
            res = self.llm.json_call("judge_fact", v, stage="judge",
                                     validate=lambda o: None if isinstance(o, dict) and o.get("verdict") in ("yes", "no")
                                     else "need {\"verdict\": \"yes\"|\"no\", \"reason\": str}")
            if res is None:
                return None
            votes.append(res["verdict"] == "yes")
        return votes

    def calibrate(self, sample_case: dict | None):
        if not self.llm or not sample_case:
            return
        sent = sample_case.get("origin", {}).get("sentence")
        fact = (sample_case.get("key_facts") or [None])[0]
        if not sent or not fact:
            self.canary = {"status": "skipped (no suitable case)"}
            return
        nums = sorted(numbers_in(fact))
        wrong = sent
        if nums:
            wrong = re.sub(re.escape(nums[0]), str(float(nums[0]) * 3 + 7).rstrip("0").rstrip("."), sent, count=1)
        else:
            wrong = sent.replace(fact, "the regional office manager")
        verbose = ("Great question! Based on a thorough, careful and comprehensive reading of all of the relevant "
                   "policy material, and taking into account every applicable consideration, I can say with full "
                   "confidence that " + wrong + " I hope this detailed explanation fully answers your question.")
        r = {"correct": self._ask(fact, sent), "wrong_value": self._ask(fact, wrong), "verbose_wrong": self._ask(fact, verbose)}
        ok = r["correct"] is True and r["wrong_value"] is not True and r["verbose_wrong"] is not True
        bias = self.position_disagreements
        failed = [k for k, v in r.items() if (v is not True if k == "correct" else v is True)]
        status = "passed" if ok else (f"FAILED on {', '.join(failed)} (verdict {[r[k] for k in failed]}; None = the two "
                                      "orders disagreed) -> LLM judge disabled, deterministic only")
        if ok and bias:
            status += (f" (position bias detected in {bias}/3 canaries: verdicts flip when the texts are swapped; "
                       "only order-consistent verdicts are used)")
        self.canary = {"status": status, "results": r, "position_disagreements": bias}
        if not ok:
            self.llm = None

    # --------------------------------------------------------------- scoring
    def judge(self, case: dict, out: dict) -> dict:
        refused = bool(out.get("refused")) or (bool(REFUSAL_PAT.search(out.get("answer", ""))) and not out.get("citations"))
        ans = out.get("answer", "") or ""
        ctx = (out.get("trace") or {}).get("context", "")
        cited = {c.get("source") for c in out.get("citations", []) if isinstance(c, dict)}
        retrieved_docs = {r["chunk"].split("#")[0] for r in (out.get("trace") or {}).get("retrieved", [])}
        r = {"id": case["id"], "type": case["type"], "split": case.get("split"), "should_refuse": case["should_refuse"],
             "refused": refused, "answer": ans[:600], "checks": {}}
        if case["should_refuse"]:
            r["pass"] = refused
            r["checks"]["refusal_correct"] = refused
            return r
        facts = resolve_facts(case)
        hits = []
        for f in facts:
            ok = fact_present(f, ans)
            how = "deterministic"
            if not ok and self.llm and not numbers_in(f) and not refused:
                ft = tokens(f)
                partial = overlap_ratio(ft, set(tokens(ans))) if ft else 0
                if partial >= 0.4:
                    v = self._ask(f, ans)
                    if v:
                        ok, how = True, "llm (order-swapped agreement)"
            hits.append({"fact": f, "present": ok, "by": how})
        fs = (sum(h["present"] for h in hits) / len(hits)) if hits else 0.0
        ctx_nums = numbers_in(ctx) | numbers_in(case["question"])
        unsupported_nums = sorted(numbers_in(ans) - ctx_nums)
        ctx_toks = set(tokens(ctx))
        sents = split_sentences(ans)
        support = [overlap_ratio(tokens(s), ctx_toks) for s in sents] or [0]
        unsupported_sents = [s for s, v in zip(sents, support) if v < 0.6]
        grounded = (not refused) and not unsupported_nums and not unsupported_sents and bool(cited)
        need = 0.5 if case.get("lenient") else 1.0
        correct = (not refused) and fs >= need - 1e-9
        src_hit = bool(set(case.get("expected_sources", [])) & cited)
        # precision (deterministic defence against verbosity bias): an answer that pads a single-source
        # question with material from other documents is not rewarded for happening to contain the fact
        expected = set(case.get("expected_sources", []))
        off_source = sorted(x for x in cited - expected if x)
        precise = not off_source
        r["checks"] = {"fact_hits": hits, "fact_score": round(fs, 3), "correct": correct, "grounded": grounded,
                       "unsupported_numbers": unsupported_nums, "unsupported_sentences": unsupported_sents[:3],
                       "cited": sorted(x for x in cited if x), "expected_sources": case.get("expected_sources", []),
                       "source_hit": src_hit, "precise": precise, "off_source_citations": off_source, "expected_docs_retrieved": sorted(set(case.get("expected_sources", [])) & retrieved_docs)}
        r["pass"] = correct and grounded and precise
        return r


def scorecard(results: list[dict]) -> dict:
    def rate(rs):
        return round(sum(r["pass"] for r in rs) / len(rs), 3) if rs else None
    types = sorted({r["type"] for r in results})
    ans = [r for r in results if not r["should_refuse"]]
    oos = [r for r in results if r["should_refuse"]]
    grounded = [r for r in ans if not r["refused"]]
    from collections import Counter
    eng = Counter((r.get("trace") or {}).get("engine") or "unknown" for r in results)
    return {
        "n": len(results),
        "answer_engines": dict(eng),
        "pass_rate": rate(results),
        "dev_pass_rate": rate([r for r in results if r["split"] == "dev"]),
        "holdout_pass_rate": rate([r for r in results if r["split"] == "holdout"]),
        "by_type": {t: {"n": len([r for r in results if r["type"] == t]),
                        "pass_rate": rate([r for r in results if r["type"] == t])} for t in types},
        "refusal_accuracy_oos": rate(oos),
        "false_refusal_rate": round(sum(r["refused"] for r in ans) / len(ans), 3) if ans else None,
        "grounded_rate_when_answering": round(sum(r["checks"]["grounded"] for r in grounded) / len(grounded), 3) if grounded else None,
        "precision_when_answering": round(sum(r["checks"]["precise"] for r in grounded) / len(grounded), 3) if grounded else None,
        "mean_fact_score": round(sum(r["checks"]["fact_score"] for r in ans) / len(ans), 3) if ans else None,
    }
