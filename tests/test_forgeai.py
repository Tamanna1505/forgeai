import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from forgeai.docs import chunk_documents, load_folder
from forgeai.factory import build
from forgeai.intake import groundability, parse_brief
from forgeai.judge import Judge
from forgeai.llm import extract_json
from forgeai.retrieval import Index
from forgeai.runtime import Agent
from forgeai.text import fact_present
from forgeai.tools import calculator, select_tools

ROOT = Path(__file__).parent.parent
HR = ROOT / "demos/hr_policy"
SP = ROOT / "demos/ship_spares"
IT = ROOT / "tests/fixtures/it_helpdesk"
IT_BRIEF = "Build a chatbot for IT helpdesk questions about laptops, passwords, VPN and printer setup for office employees."


def _req(brief):
    return {"scope": "", "clarifications": [], "tool_topics": []}


# ------------------------------------------------------------------ units
def test_extract_json_survives_small_model_noise():
    assert extract_json('Sure!\n```json\n{"a": [1,2,],}\n```') == {"a": [1, 2]}
    assert extract_json("blah {\"x\": \"}\"} trailing") == {"x": "}"}
    assert extract_json("no json here") is None


def test_fact_matcher_is_strict_on_numbers():
    assert fact_present("25 working days", "You get 25 working days of leave.")
    assert not fact_present("25 working days", "You get 27 working days of leave.")
    assert fact_present("USD 1,275.00", "Price is USD 1275.00")


def test_calculator_is_safe():
    assert calculator("3 * 412.50")["result"] == 1237.5
    assert not calculator("__import__('os').system('ls')")["ok"]


@pytest.mark.parametrize("brief,docs,expect", [
    ((HR / "brief.txt").read_text(), HR / "docs", set()),
    ((SP / "brief.txt").read_text(), SP / "docs", {"csv_lookup", "calculator", "current_date"}),
    ("An assistant for our port captains that answers questions from the berthing manual and gives the weather "
     "forecast for the port.", HR / "docs", {"weather"}),
])
def test_tool_selection_attaches_only_what_brief_needs(brief, docs, expect):
    attached, rejected = select_tools(brief, _req(brief), load_folder(docs))
    assert {t["name"] for t in attached} == expect
    assert all(r["reason"] for r in rejected)


def test_groundability_guard_flags_gap():
    docs = load_folder(HR / "docs")
    g = {x["topic"]: x["status"] for x in groundability(["annual leave", "payroll tax deductions"], Index(chunk_documents(docs)))}
    assert g["annual leave"] == "supported" and g["payroll tax deductions"] == "unsupported"


def test_brief_parser():
    p = parse_brief(IT_BRIEF)
    assert "printer setup" in p["topics"] and p["main_subject"] == "IT helpdesk"


def test_judge_catches_ungrounded_numbers_and_wrong_refusal():
    j = Judge(None)
    case = {"id": "x", "type": "answerable", "should_refuse": False, "key_facts": ["25 working days"],
            "expected_sources": ["a.pdf"], "question": "how much leave?"}
    out = {"answer": "You get 25 working days plus 3 bonus days.", "citations": [{"source": "a.pdf"}], "refused": False,
           "trace": {"context": "Staff get 25 working days of leave.", "retrieved": [{"chunk": "a.pdf#c0"}]}}
    r = j.judge(case, out)
    assert r["checks"]["correct"] and not r["checks"]["grounded"] and not r["pass"]
    oos = {"id": "y", "type": "out_of_scope", "should_refuse": True, "question": "poem?"}
    assert not j.judge(oos, out)["pass"]


# ------------------------------------------------------------ end to end
@pytest.fixture(scope="module")
def it_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("runs") / "it"
    build(IT_BRIEF, str(IT / "docs"), str(out), quiet=True)
    return out


def test_unseen_corpus_produces_all_artifacts(it_run):
    for f in ["requirements.json", "requirements.md", "agent.json", "evals.json", "iterations.json",
              "scorecard.json", "report.md", "results_final.json", "tournament.json"]:
        assert (it_run / f).exists(), f
    req = json.loads((it_run / "requirements.json").read_text())
    assert any(u["topic"] == "printer setup" for u in req["unsupported_requests"])
    assert len(req["clarifications"]) <= 5


def test_eval_set_is_verified(it_run):
    ev = json.loads((it_run / "evals.json").read_text())
    cases = ev["cases"]
    assert len(cases) >= 20
    assert {"answerable", "out_of_scope", "cross_doc", "ambiguous"} <= {c["type"] for c in cases}
    docs = {d.id: d for d in load_folder(it_run / "knowledge")}
    for c in cases:
        for f in c.get("key_facts", []):
            assert any(fact_present(f, docs[s].text) for s in c["expected_sources"]), (c["id"], f)
    assert {c["split"] for c in cases} == {"dev", "holdout"}


def test_iteration_log_and_report_are_honest(it_run):
    hist = json.loads((it_run / "iterations.json").read_text())
    assert hist[0]["label"] == "baseline" and len(hist) <= 5
    rep = (it_run / "report.md").read_text()
    assert "What still fails" in rep and "held-out" in rep and "offline" in rep


def test_runner_loads_any_definition(it_run):
    a = Agent.load(it_run / "agent.json")
    r = a.answer("How long is an account locked after failed sign-in attempts?")
    assert not r["refused"] and "30 minutes" in r["answer"] and r["citations"]
    assert a.answer("What is the capital of Peru?")["refused"]


def test_flaky_llm_backend_never_crashes(tmp_path):
    port = 11987
    proc = subprocess.Popen([sys.executable, str(ROOT / "tests/mock_llm_server.py"), str(port)])
    try:
        time.sleep(1.0)
        out = tmp_path / "mock"
        build(IT_BRIEF, str(IT / "docs"), str(out), backend="ollama", model="mock-small",
              base_url=f"http://127.0.0.1:{port}", quiet=True, n_evals=20)
        d = json.loads((out / "agent.json").read_text())
        assert not any(t["name"] == "weather" for t in d["tools"])  # LLM voted weather; evidence gate must overrule
        assert "weather" not in d["system_prompt"]                  # LLM prompt mentioned it; repair must strip it
        req = json.loads((out / "requirements.json").read_text())
        assert "company car policy" in req["provenance"].get("llm_topics_rejected", [])
        sc = json.loads((out / "scorecard.json").read_text())
        assert "position bias" in sc["judge_canary"]["status"] or "FAILED" in sc["judge_canary"]["status"]
    finally:
        proc.terminate()
