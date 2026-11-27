"""Orchestrator: brief + documents -> tested agent + evidence."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .docs import load_folder
from .evalgen import generate_evals
from .generator import generate_definition, variants
from .intake import Interviewer, human_checkpoint, requirements_md, run_intake
from .judge import Judge, scorecard
from .llm import LLM, Budget
from .optimizer import optimize, run_eval
from .report import build_report
from .runtime import Agent


def _dump(p: Path, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


class Logger:
    def __init__(self, path: Path, quiet=False):
        self.path, self.quiet = path, quiet

    def __call__(self, stage, msg):
        line = {"t": time.strftime("%H:%M:%S"), "stage": stage, "msg": msg}
        with open(self.path, "a") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        if not self.quiet:
            print(f"[{line['t']}] {stage:<10} {msg}", flush=True)


def build(brief: str, docs_dir: str, out_dir: str, backend="offline", model=None, base_url=None,
          agent_model=None, judge_model=None, interview="unattended", answers=None, n_evals=30, max_iter=3,
          max_tokens=None, max_seconds=None, min_gain=0.0, approve=False, tournament=True, seed=13,
          quiet=False, requirements_override: dict | None = None, api_key: str | None = None) -> dict:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(docs_dir, out / "knowledge", ignore=shutil.ignore_patterns(".*"))
    log = Logger(out / "factory_log.jsonl", quiet)
    budget = Budget(max_tokens=max_tokens, max_seconds=max_seconds)
    worker = LLM(backend, model, base_url, budget=budget, log_path=out / "llm_calls.jsonl", role="worker", api_key=api_key)
    agent_llm = LLM(backend, agent_model or model, base_url, budget=budget, log_path=out / "llm_calls.jsonl",
                    role="agent", temperature=0.0, api_key=api_key)
    judge_llm = LLM(backend, judge_model or model, base_url, budget=budget, log_path=out / "llm_calls.jsonl",
                    role="judge", temperature=0.0, api_key=api_key)
    backends = {"worker": worker.describe(), "agent": agent_llm.describe(), "judge": judge_llm.describe()}
    log("factory", f"backend={backend} model={model} available={backends['worker']['available']}")
    if backend != "offline" and not backends["worker"]["available"]:
        log("factory", "WARNING: model server unreachable - every stage will use its deterministic heuristic")
    (out / "brief.txt").write_text(brief)

    docs = load_folder(out / "knowledge")
    if not docs:
        raise SystemExit(f"no supported documents in {docs_dir}")
    log("intake", f"{len(docs)} documents: {[d.id for d in docs]}")

    # 1-2. intake + groundability guard
    if requirements_override:
        req = requirements_override
        log("intake", "re-using requirements from previous run (regression mode)")
    else:
        req = run_intake(brief, docs, worker, Interviewer(interview, answers), log)
    if approve:
        req = human_checkpoint(req, out)
    _dump(out / "requirements.json", req)
    (out / "requirements.md").write_text(requirements_md(req))
    if req["unsupported_requests"]:
        log("guard", "FLAGGED unsupported: " + "; ".join(u["topic"] for u in req["unsupported_requests"]))

    # 3. agent generator
    definition = generate_definition(req, docs, worker, agent_llm.describe(), log)
    _dump(out / "agent_v0_draft.json", definition)

    # 4. evals
    ev = generate_evals(docs, req, definition, worker, n_total=n_evals, seed=seed, log=log)
    _dump(out / "evals.json", ev)
    cases = ev["cases"]

    # 5. judge (+ canaries)
    judge = Judge(judge_llm, agent_model=agent_llm.model if agent_llm.available() else None)
    judge.calibrate(next((c for c in cases if c["type"] == "answerable" and c.get("origin")), None))
    log("judge", f"LLM judge canary: {judge.canary['status']}")

    # stretch: prompt tournament on DEV only
    tour = None
    if tournament:
        cands = []
        dev = [c for c in cases if c["split"] == "dev"]
        for name, d in variants(definition, req):
            if budget.exhausted() and cands:
                log("tournament", f"budget exhausted; skipping candidate {name}")
                continue
            res, sc_dev = run_eval(Agent(d, out, agent_llm), dev, judge)
            degraded = agent_llm.available() and any(
                "extractive" in str((r.get("trace") or {}).get("engine")) for r in res) and budget.exhausted()
            cands.append({"name": name, "dev_pass_rate": sc_dev["pass_rate"], "pass_rate": sc_dev["pass_rate"],
                          "engines": sc_dev["answer_engines"], "complete": not degraded, "definition": d})
        complete = [c for c in cands if c["complete"]] or cands
        if len(complete) < len(cands):
            log("tournament", f"{len(cands) - len(complete)} candidate(s) excluded: budget ran out while scoring them")
        cands = complete + [c for c in cands if c not in complete]
        cands.sort(key=lambda c: (not c["complete"], -(c["dev_pass_rate"] or 0), len(c["definition"]["system_prompt"])))
        winner = cands[0]
        definition = winner["definition"]
        tour = {"winner": winner["name"], "rule": "highest dev pass rate; ties -> shortest system prompt",
                "candidates": [{k: v for k, v in c.items() if k != "definition"} for c in cands]}
        log("tournament", " | ".join(f"{c['name']}={c['dev_pass_rate']}" for c in cands) + f" -> {winner['name']}")
        _dump(out / "tournament.json", tour | {"prompts": {c["name"]: c["definition"]["system_prompt"] for c in cands}})
    _dump(out / "agent_v1_initial.json", definition)

    # 6. critic-optimizer
    final = optimize(definition, out, cases, judge, agent_llm, budget, max_iter=max_iter, min_gain=min_gain, log=log)
    final["definition"]["eval_summary"] = {k: final["scorecard"][k] for k in ("pass_rate", "dev_pass_rate", "holdout_pass_rate")}
    _dump(out / "agent.json", final["definition"])
    _dump(out / "iterations.json", final["history"])
    _dump(out / "results_final.json", final["results"])
    _dump(out / "scorecard.json", {"final": final["scorecard"],
                                   "per_iteration": [{"iteration": h["iteration"], "label": h["label"],
                                                      **({k: h["scorecard"][k] for k in ("pass_rate", "dev_pass_rate", "holdout_pass_rate")} if "scorecard" in h else {}),
                                                      "failures": h.get("failures")} for h in final["history"]],
                                   "budget": budget.snapshot(), "backends": backends,
                                   "judge_canary": judge.canary})
    # 7. report
    ctx = {"requirements": req, "final": final, "history": final["history"], "backends": backends,
           "judge_canary": judge.canary, "self_preference_risk": judge.self_preference_risk, "tournament": tour,
           "cases": cases, "eval_stats": ev["generation_stats"], "budget": budget.snapshot()}
    (out / "report.md").write_text(build_report(ctx))
    log("factory", f"done: final {final['scorecard']['pass_rate']} (dev {final['scorecard']['dev_pass_rate']}, "
                   f"holdout {final['scorecard']['holdout_pass_rate']}) -> {out / 'agent.json'}")
    return final


def regress(old_run: str, new_docs: str, out_dir: str, **kw) -> dict:
    """Stretch: documents changed -> rebuild with the old requirements, re-run the OLD eval set, report breakage."""
    old = Path(old_run)
    req = json.loads((old / "requirements.json").read_text())
    old_cases = json.loads((old / "evals.json").read_text())["cases"]
    old_res = {r["id"]: r for r in json.loads((old / "results_final.json").read_text())}
    build(req["brief"], new_docs, out_dir, requirements_override=req, **kw)
    out = Path(out_dir)
    new_def = json.loads((out / "agent.json").read_text())
    agent = Agent(new_def, out)
    from .docs import load_folder as _lf
    from .text import fact_present
    new_docs_l = {d.id: d for d in _lf(out / "knowledge")}
    judge = Judge(None)
    res, sc = run_eval(agent, old_cases, judge)
    rows = []
    for r in res:
        c = next(x for x in old_cases if x["id"] == r["id"])
        stale = [f for f in c.get("key_facts", []) if not any(
            fact_present(f, new_docs_l[s].text) for s in c.get("expected_sources", []) if s in new_docs_l)]
        was = old_res.get(r["id"], {}).get("pass")
        status = ("still passes" if r["pass"] and was else "fixed" if r["pass"] else
                  "BROKE: source changed (expected fact no longer in documents)" if (was and stale) else
                  "BROKE: agent regression" if was else "still fails")
        rows.append({"id": r["id"], "question": c["question"], "was": was, "now": r["pass"], "status": status,
                     "stale_facts": stale})
    _dump(out / "regression.json", {"old_run": str(old), "scorecard_old_evals_on_new_agent": sc, "cases": rows})
    L = ["# Regression report", "", f"Old run: `{old}` → new documents: `{new_docs}`", "",
         f"Old eval set on regenerated agent: {sc['pass_rate']:.0%} (was {sum(1 for v in old_res.values() if v['pass']) / len(old_res):.0%}).", "",
         "| case | was | now | status |", "|---|---|---|---|"]
    L += [f"| {r['id']} | {'✓' if r['was'] else '✗'} | {'✓' if r['now'] else '✗'} | {r['status']} |" for r in rows
          if r["was"] != r["now"] or "BROKE" in r["status"]]
    (out / "regression.md").write_text("\n".join(L) + "\n")
    return {"scorecard": sc, "cases": rows}
