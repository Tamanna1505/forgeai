"""ForgeAI web UI: build and test an agent from a brief + documents, then chat with it.

    streamlit run app.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import streamlit as st

from forgeai.runtime import Agent
from forgeai.llm import LLM
from forgeai import ui_helpers as H

st.set_page_config(page_title="ForgeAI", page_icon="🛠️", layout="wide")

# Hosted deployments can configure the backend via secrets (Streamlit Cloud) or env vars (Docker/HF/Render).
try:
    for k in ("FORGEAI_BACKEND", "FORGEAI_MODEL", "FORGEAI_BASE_URL", "OPENAI_API_KEY"):
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass

ss = st.session_state
ss.setdefault("built_dirs", [])
ss.setdefault("histories", {})


@st.cache_data(ttl=30, show_spinner=False)
def server_reachable(backend, model, base_url, api_key):
    # cached: the build view reruns every 1.5 s, and an unreachable server costs a 5 s ping each time
    return LLM(backend, model, base_url, api_key=api_key).available()


def pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


# ------------------------------------------------------------------ sidebar: model backend
with st.sidebar:
    st.header("Model backend")
    env = H.backend_from_env()
    options = ["offline", "ollama", "openai"]
    backend = st.selectbox("Backend", options, index=options.index(env["backend"]) if env["backend"] in options else 0,
                           help="offline = no model: deterministic heuristics + extractive answers. "
                                "ollama = local Ollama server. openai = any OpenAI-compatible endpoint.")
    model = base_url = api_key = None
    if backend != "offline":
        model = st.text_input("Model", value=env["model"] or ("qwen2.5:7b-instruct" if backend == "ollama" else ""))
        default_url = env["base_url"] or ("http://localhost:11434" if backend == "ollama" else "")
        base_url = st.text_input("Base URL", value=default_url,
                                 help="OpenAI-compatible example: https://router.huggingface.co/v1")
        if backend == "openai":
            api_key = st.text_input("API key", type="password",
                                    help="Used only for this browser session; leave blank to use the server's key.") or None
    cfg = {"backend": backend, "model": model or None, "base_url": base_url or None, "api_key": api_key}
    if backend != "offline":
        ok = server_reachable(backend, cfg["model"], cfg["base_url"], api_key)
        (st.success if ok else st.error)("Model server reachable" if ok else
                                         "Model server not reachable: every stage will fall back to heuristics")
    else:
        st.info("Offline mode: no language model. Results show the pipeline and its checks, not LLM quality.")
    st.caption("Docs: see README.md in the repository.")

st.title("🛠️ ForgeAI")
st.caption("Brief + documents → interviewed requirements → agent → generated evals → judged, "
           "diagnosed and fixed → shipped with an honest report.")
tab_build, tab_chat = st.tabs(["Build an agent", "Chat with an agent"])

# ------------------------------------------------------------------ build tab
with tab_build:
    src = st.radio("Documents", ["Use a demo folder", "Upload my own"], horizontal=True)
    if src == "Use a demo folder":
        demo = st.selectbox("Demo", list(H.DEMOS))
        st.caption("Files: " + ", ".join(p.name for p in sorted(H.demo_docs(demo).iterdir()) if p.is_file()))
        brief = st.text_area("Brief (one paragraph)", value=H.demo_brief(demo), height=110, key=f"brief_{demo}")
        uploads = None
    else:
        brief = st.text_area("Brief (one paragraph)", height=110, key="brief_upload",
                             placeholder="I need an assistant that answers HR policy questions for shore staff…")
        uploads = st.file_uploader("Document folder (pdf, txt, md, csv, docx, html, json)", accept_multiple_files=True,
                                   type=[e.lstrip(".") for e in sorted(H.SUPPORTED)])
    with st.expander("Run options"):
        c1, c2, c3 = st.columns(3)
        n_evals = c1.number_input("Eval cases", 20, 40, 30)
        max_iter = c2.number_input("Max optimizer iterations", 0, 3, 3)
        max_minutes = c3.number_input("Time budget (minutes, 0 = none)", 0, 60, 0)
        tournament = st.checkbox("Prompt tournament", value=True)

    running = "job" in ss and not ss.job.done
    if st.button("1 · Read brief & draft the interview", type="primary", disabled=running):
        if not brief.strip():
            st.error("Write a brief first.")
        elif src == "Upload my own" and not uploads:
            st.error("Upload at least one document.")
        else:
            job_dir = H.new_job_dir("ui")
            docs_dir = job_dir / "input_docs"
            if uploads:
                saved = H.save_uploads(uploads, docs_dir)
                if not saved:
                    st.error("None of the uploaded files has a supported type.")
                    st.stop()
            else:
                docs_dir = H.demo_docs(demo)
            with st.spinner("Inspecting documents and checking the brief against them…"):
                try:
                    qs, req = H.preview_questions(brief, docs_dir, cfg)
                except Exception as e:
                    st.error(f"Could not read the inputs: {e}")
                    st.stop()
            ss.prep = {"job_dir": str(job_dir), "docs_dir": str(docs_dir), "brief": brief, "questions": qs,
                       "unsupported": req["unsupported_requests"], "tool_topics": req["tool_topics"]}
            ss.pop("job", None)

    if "prep" in ss and "job" not in ss:
        prep = ss.prep
        st.subheader("Groundability guard")
        if prep["unsupported"]:
            for u in prep["unsupported"]:
                st.warning(f"The documents do not support **{u['topic']}** ({u['status']}, coverage {u['coverage']}). "
                           "The agent will refuse it rather than hallucinate.")
        else:
            st.success("Every topic named in the brief is supported by the documents.")
        st.subheader(f"Interview ({len(prep['questions'])} question(s), max 5)")
        with st.form("interview"):
            answers = {q["id"]: st.text_input(q["q"], value=q["default"], key=f"q_{q['id']}")
                       for q in prep["questions"]}
            go = st.form_submit_button("2 · Build & test the agent", type="primary")
        if go:
            out = Path(prep["job_dir"]) / "run"
            ss.job = H.BuildJob(prep["brief"], prep["docs_dir"], out, cfg, answers, n_evals=int(n_evals),
                                max_iter=int(max_iter), tournament=tournament,
                                max_seconds=(max_minutes * 60) or None).start()
            st.rerun()

    if "job" in ss:
        job = ss.job
        if not job.done:
            with st.status("ForgeAI is building and testing the agent…", expanded=True):
                for line in job.log_lines()[-14:]:
                    st.write(f"`{line['t']}` **{line['stage']}** — {line['msg'][:300]}")
            time.sleep(1.5)
            st.rerun()
        elif job.error:
            st.error("The factory stopped with an error.")
            st.code(job.error)
        else:
            run_dir = str(job.out_dir)
            if run_dir not in ss.built_dirs:
                ss.built_dirs.append(run_dir)
            S = H.run_summary(run_dir)
            sc = S["scorecard"]
            st.success("Agent built and tested.")
            m = st.columns(5)
            m[0].metric("Held-out pass rate", pct(sc["holdout_pass_rate"]))
            m[1].metric("All cases", pct(sc["pass_rate"]),
                        delta=None if S["baseline"] is None else f"{(sc['pass_rate'] - S['baseline']) * 100:+.0f} pts vs baseline")
            m[2].metric("Refusal accuracy", pct(sc["refusal_accuracy_oos"]))
            m[3].metric("Grounded answers", pct(sc["grounded_rate_when_answering"]))
            m[4].metric("Tools attached", ", ".join(t["name"] for t in S["agent"]["tools"]) or "none")
            st.download_button("Download all artifacts (.zip)", H.zip_run(run_dir), file_name="forgeai_run.zip",
                               mime="application/zip")
            r1, r2, r3, r4, r5 = st.tabs(["Report", "Requirements", "Iterations", "Eval cases", "Agent definition"])
            with r1:
                st.markdown(S["report_md"])
            with r2:
                st.markdown(S["requirements_md"])
            with r3:
                st.dataframe(S["iterations"], width="stretch")
            with r4:
                st.dataframe(S["cases"], width="stretch")
            with r5:
                st.json(S["agent"], expanded=False)
            st.info("Open the **Chat with an agent** tab to talk to it.")

# ------------------------------------------------------------------ chat tab
with tab_chat:
    agents = H.list_agents(ss.built_dirs)
    if not agents:
        st.info("No agents yet — build one first.")
    else:
        labels = list(agents)
        label = st.selectbox("Agent", labels, index=len(labels) - 1 if ss.built_dirs else 0)
        path = agents[label]
        d = json.loads(Path(path).read_text())
        st.caption(f"**{d['name']}** · {len(d['knowledge']['documents'])} document(s) · tools: "
                   f"{', '.join(t['name'] for t in d['tools']) or 'none'} · evals: "
                   f"{pct((d.get('eval_summary') or {}).get('holdout_pass_rate'))} held-out")
        key = f"{path}|{cfg['backend']}|{cfg['model']}|{cfg['base_url']}"
        if ss.get("agent_key") != key:
            llm = LLM(cfg["backend"], cfg["model"], cfg["base_url"], role="agent", temperature=0.0,
                      api_key=cfg["api_key"]) if cfg["backend"] != "offline" else None
            ss.agent_obj, ss.agent_key = Agent.load(path, llm), key
        hist = ss.histories.setdefault(path, [])
        if st.button("Clear conversation"):
            hist.clear()
        for turn in hist:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])
                if turn.get("meta"):
                    with st.expander("sources, tools & trace"):
                        st.json(turn["meta"], expanded=False)
        q = st.chat_input("Ask the agent…")
        if q:
            hist.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Retrieving and answering…"):
                    r = ss.agent_obj.answer(q)
                srcs = list(dict.fromkeys(c["source"] for c in r.get("citations", [])))
                body = r["answer"] + (f"\n\n_Sources: {', '.join(srcs)}_" if srcs else "")
                if r.get("refused"):
                    body = "🚫 " + body
                st.markdown(body)
                meta = {"refused": r.get("refused"), "refusal_reason": r.get("refusal_reason"),
                        "citations": r.get("citations"), "tool_calls": r.get("tool_calls"),
                        "trace": {k: v for k, v in r.get("trace", {}).items() if k != "context"}}
                with st.expander("sources, tools & trace"):
                    st.json(meta, expanded=False)
            hist.append({"role": "assistant", "content": body, "meta": meta})
