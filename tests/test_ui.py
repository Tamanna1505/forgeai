import io
import runpy
import sys
import time
from pathlib import Path

import pytest

from forgeai import ui_helpers as H

ROOT = Path(__file__).parent.parent
OFFLINE = {"backend": "offline", "model": None, "base_url": None}


class _Upload:
    def __init__(self, name, data):
        self.name, self._d = name, data

    def getvalue(self):
        return self._d


def test_save_uploads_rejects_paths_and_types(tmp_path):
    files = [_Upload("../../etc/evil.txt", b"hello policy text"), _Upload("ok.md", b"# T\nbody"),
             _Upload("run.exe", b"x"), _Upload(".hidden.txt", b"x")]
    saved = H.save_uploads(files, tmp_path / "docs")
    assert sorted(saved) == ["evil.txt", "ok.md"]
    assert not (tmp_path / "etc").exists() and (tmp_path / "docs" / "evil.txt").exists()


def test_preview_job_summary_zip(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGEAI_WORKDIR", str(tmp_path))
    name = "IT helpdesk (Markdown + text)"
    qs, req = H.preview_questions(H.demo_brief(name), H.demo_docs(name), OFFLINE)
    assert 1 <= len(qs) <= 5 and any(u["topic"] == "printer setup" for u in req["unsupported_requests"])
    answers = {q["id"]: q["default"] for q in qs}
    answers[qs[0]["id"]] = "Refuse and point to it-support@corp.example"
    job = H.BuildJob(H.demo_brief(name), H.demo_docs(name), H.new_job_dir("t") / "run", OFFLINE, answers,
                     n_evals=20).start()
    for _ in range(240):
        if job.done:
            break
        time.sleep(0.5)
    assert job.done and job.error is None, job.error
    assert job.log_lines() and job.log_lines()[-1]["stage"] == "factory"
    S = H.run_summary(job.out_dir)
    assert S["iterations"][0]["outcome"] == "baseline" and len(S["cases"]) >= 20
    assert any(c["source"] == "requester (answers file)" for c in
               __import__("json").loads((job.out_dir / "requirements.json").read_text())["clarifications"])
    import zipfile
    z = zipfile.ZipFile(io.BytesIO(H.zip_run(job.out_dir)))
    assert any(n.endswith("report.md") for n in z.namelist())
    assert any(k.startswith("built here") for k in H.list_agents([job.out_dir]))
    assert any(k.startswith("demo ·") for k in H.list_agents())


def _run_app(stub):
    try:
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        return "ok"
    except stub.Rerun:
        return "rerun"
    except stub.Stop:
        return "stop"


def test_app_script_full_flow_with_stub(tmp_path, monkeypatch):
    """Drives app.py through: read brief -> interview -> build (with reruns) -> results -> chat."""
    sys.path.insert(0, str(Path(__file__).parent))
    import streamlit_stub as stub
    monkeypatch.setitem(sys.modules, "streamlit", stub.as_module())
    monkeypatch.setenv("FORGEAI_WORKDIR", str(tmp_path))
    mod = sys.modules["streamlit"]
    mod.PRESS.update({"Demo": "IT helpdesk (Markdown + text)", "1 · Read brief": True})
    assert _run_app(stub) == "ok"
    assert "prep" in mod.session_state and mod.session_state.prep["unsupported"]
    mod.PRESS.clear()
    mod.PRESS.update({"Demo": "IT helpdesk (Markdown + text)", "2 · Build": True})
    assert _run_app(stub) == "rerun"  # job started
    mod.PRESS.clear()
    mod.PRESS.update({"Demo": "IT helpdesk (Markdown + text)"})
    for _ in range(200):
        if _run_app(stub) == "ok":
            break
    assert mod.session_state.job.done and mod.session_state.job.error is None
    assert ("metric", ("Held-out pass rate",)) in mod.CALLS
    mod.PRESS.update({"Agent": None, "Ask the agent": "How long are accounts locked after failed sign-in attempts?"})
    assert _run_app(stub) == "ok"
    hist = list(mod.session_state.histories.values())[-1]
    assert hist[-1]["role"] == "assistant" and "30 minutes" in hist[-1]["content"]
