---
title: ForgeAI
emoji: 🛠️
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Builds, tests and ships grounded agents from a brief
---

# ForgeAI — the machine that builds the chatbot

ForgeAI takes a one-paragraph brief and a folder of documents. Running unattended, it produces a **working,
tested agent**: requirements, system prompt, retrieval configuration, tool selection, output contract and a
generated eval set. It then improves the agent through a critic–optimizer loop and ships it with an
**honest quality report**.

```bash
# offline (no model needed) — deterministic heuristics everywhere
python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out runs/hr_policy

# with a small open model via Ollama (recommended for the review)
ollama pull qwen2.5:7b-instruct            # or llama3.1:8b, qwen2.5:3b, ...
python -m forgeai build --brief "<paragraph>" --docs <folder> --out runs/review \
       --backend ollama --model qwen2.5:7b-instruct [--judge-model llama3.1:8b] [--max-seconds 1500]

# chat with ANY produced agent (generic runner)
python -m forgeai chat runs/review/agent.json [--backend ollama --model qwen2.5:7b-instruct] [--trace]
python -m forgeai ask  runs/review/agent.json "How many days of annual leave do I get?"
```

**Web UI** (factory + chat runner): `streamlit run app.py`. Pick a demo folder or upload your own documents,
write the brief, answer the ≤5 interview questions, and watch the build log stream. You then get the scorecard,
report, requirements, iteration table and eval cases, plus a zip of all artifacts, and can chat with the agent (or with
the committed demo agents) with sources, tool calls and the retrieval trace for each answer. Free-tier hosting
steps (Streamlit Community Cloud, Hugging Face Spaces, Render) are in [DEPLOY.md](DEPLOY.md).

Requirements: Python ≥ 3.10, `numpy scikit-learn pypdf pdfplumber requests jsonschema` (`pip install -r requirements.txt`).
Any OpenAI-compatible server (llama.cpp, vLLM, LM Studio) also works: `--backend openai --base-url http://host:8080/v1 --model <name>`.

## Pipeline

```mermaid
flowchart LR
  B[brief] --> I[1 Intake interviewer<br/>≤5 questions]
  D[documents] --> I
  I --> G[2 Groundability guard<br/>flags unsupported topics]
  G --> R[requirements.json/.md]
  R --> A[3 Agent generator<br/>prompt · retrieval · tools · contract]
  R --> E[4 Eval generator<br/>verified cases, dev/held-out split]
  A --> T[Prompt tournament<br/>dev split]
  T --> L{6 Critic–optimizer ≤3 iters}
  E --> L
  L -->|run| J[5 Judge<br/>deterministic + guarded LLM]
  J -->|classify failures| L
  L --> O[agent.json · scorecard · 7 report.md]
  O --> C[8 generic chat runner]
```

| # | Requirement | Where | How |
|---|---|---|---|
| 1 | Intake interviewer | `intake.py` | Parses the brief (topics, audience, tone, must-refuse, contact) and profiles the folder (headings, CSV columns). Asks **at most 5** questions, only about what's missing. Modes: `--interactive` (CLI dialogue), `--answers file.json`, or unattended defaults that are recorded as *assumptions*. Writes `requirements.json` + `requirements.md`. |
| 2 | Groundability guard | `intake.groundability` | Every topic named in the brief is scored by idf-weighted term coverage against the corpus (an LLM gives a second opinion on borderline cases). Unsupported topics are flagged in the requirements, put to the requester as a question, become refusal rules with the requester's redirect, and become out-of-scope eval cases. |
| 3 | Agent generator | `generator.py` | Declarative `agent.json`: system prompt (template, or LLM-written then **validated and repaired** for mandatory clauses and unattached-tool mentions), chunking derived from the documents' section lengths, hybrid retrieval and an answerability gate, policies, a JSON-schema output contract. **Tools come through an evidence gate**: a tool is attached only when the brief or the requester's answers name its capability (and a CSV exists, for lookups); an LLM vote is recorded but can't overrule the evidence. |
| 4 | Eval generator | `evalgen.py`, prompts in `forgeai/prompts/evalgen_*.txt` | ≥20 cases (default 30): answerable (source doc + key facts), cross-document, messy or paraphrased edge cases, out-of-scope (guard-flagged gaps, near-miss workplace questions, off-domain), and tool cases whose expected values are **computed from the table**. Every case is verified: facts must occur verbatim in the source, the question must not leak the answer, LLM questions must be anchored to their passage, and out-of-scope questions must *not* be answerable from the corpus. Rejections are counted in the report. Stratified **dev / held-out** split. |
| 5 | Judge | `judge.py` | Deterministic first: fact recall (numbers must match exactly), grounding (every number and sentence supported by the retrieved context, citation present), **precision** (no padding from unrelated documents, which counters verbosity bias), refusal correctness. The LLM judge may only *upgrade* a paraphrased non-numeric fact. It must pass **canaries** first (correct / wrong-value / verbose-wrong); every verdict is asked in **both orders** and used only when both agree (position bias); a separate `--judge-model` is supported, and the report flags when judge model = agent model (self-preference). |
| 6 | Critic–optimizer | `optimizer.py` | Each dev failure is classified as `retrieval_miss / prompt_defect / hallucination / wrong_refusal`. One targeted fix per category comes from a ranked catalogue (top_k, chunking, fuzzy vocabulary, max-margin threshold calibration, OOV guard, refusal rules, multi-source, sentence budget, prompt patches appended, never regenerated). Each fix is evaluated **separately**, the best is kept only if **dev** improves, otherwise reverted. Held-out cases are never used for decisions. ≤3 iterations, each logged with what changed, why, which cases, before/after scores, and the fixed/broken cases. |
| 7 | Honest reporting | `report.py` → `report.md` | Leads with the held-out number, the answer-engine mix (model vs fallback), judge canary results, groundability flags, and the tool decisions with reasons. Then the per-iteration scorecard, change log, **an overfitting alarm when a kept change broke held-out cases**, and every remaining failure with its diagnosis and why it persists. |
| 8 | Runnable product | `runtime.py`, `python -m forgeai chat` | Loads any definition; retrieval, tools, answerability gate, JSON contract, post-checks (citations must be real, ungrounded numbers stripped), extractive fallback. |
| 9 | Two demos | `runs/hr_policy`, `runs/ship_spares` | Complete artifacts committed (see below). |

**Stretch goals done:** prompt tournament (`tournament.json`, compared on dev only and excluding any candidate the
budget cut short); token/time budget with graceful degradation to heuristics and `--min-gain` early stop; human
checkpoint (`--approve`: approve or edit requirements before generation); regression mode (`forgeai regress`,
which tells a source change apart from an agent regression); a
web UI (`app.py`, Streamlit) with deployment files for free hosting (`Dockerfile`, `.streamlit/config.toml`,
[DEPLOY.md](DEPLOY.md)).
**Not done:** a hand-written human-baseline agent.

## Things the factory checks because it doesn't trust itself

- LLM JSON goes through extract → validate → retry with the error fed back → deterministic fallback, and every call and fallback is logged (`llm_calls.jsonl`).
- Intake topics the model invents (not present in the brief) are rejected.
- Eval facts must occur in the source, questions must not contain the answer, and "out-of-scope" questions that the corpus can actually answer are discarded.
- Generated system prompts are checked for grounding/refusal/citation/JSON clauses and for unattached tools, then repaired.
- The judge's own biases are tested with canaries before it may vote; numbers and refusals are never left to the LLM.
- Dev/held-out separation, separate evaluation of every candidate fix, and reverts when there's no gain.
- The report says which answers came from the model and which from the fallback, and flags budget exhaustion.

## Demo runs (committed in full)

| run | brief stresses | tools chosen | guard flagged | baseline → final | held-out |
|---|---|---|---|---|---|
| `runs/hr_policy` | 3 HR PDFs; interview answered on the CLI (`console_transcript.txt`) | none (all 4 rejected, with reasons) | payroll tax deductions | 90% → 97% | 89% (the held-out "weather in Oslo?" question is answered with the hotel-cap clause because "Oslo" appears in it; the optimizer never sees held-out cases, so it stays a reported failure) |
| `runs/ship_spares` | catalogue CSV + 2 supplier PDFs + procedure PDF; fully unattended | csv_lookup, calculator, current_date (weather rejected) | customs duty rates | 87% → 87% (all 3 fixes reverted) | 78% (typos and synonyms defeat lexical retrieval; one padded answer) |
| `runs/hr_policy_v2_regression` | leave policy v5.0 | — | — | old evals: 93% | 1 case broke **because the source changed** (sick pay 15 → 20 days) |

Each run folder contains `requirements.{json,md}`, `agent_v0_draft.json`, `agent_v1_initial.json` (after the
tournament), `agent.json` (final), `evals.json` (with generation stats), `tournament.json`, `iterations.json`,
`results_final.json`, `scorecard.json`, `report.md`, `factory_log.jsonl`, `console_transcript.txt` and
`knowledge/` (a copy of the documents, so the agent is self-contained).

> ⚠ **The committed demos were produced with `--backend offline`**, because the build environment had no
> model runtime. Every stage ran its deterministic heuristic and the agent answers extractively. The LLM path
> (`--backend ollama|openai`) was exercised end to end only against `tests/mock_llm_server.py`, a deliberately
> unreliable fake model (malformed JSON, invented facts, hallucinated numbers, a position-biased judge). It has
> **not** been run against a real model. Re-run the demos with Ollama to get LLM-backed numbers. Expect a run of
> 30 evals with the tournament and 3 iterations to make a few hundred model calls (roughly 10–25 minutes for a
> 7B model on a laptop GPU). Use `--no-tournament`, `--n-evals 20` or `--max-seconds` to bound it.

The demo documents are synthetic. `demos/SYNTHESIS_PROMPTS.md` holds the prompts, and `python demos/synthesize.py` rebuilds the PDFs and the CSV.

## Tests

`python -m pytest -q tests` covers the web UI (helper layer, plus a click-through of `app.py` from brief to chat
using a Streamlit stand-in, `tests/streamlit_stub.py`), the units (JSON extraction, fact matcher, safe calculator, tool selection per
brief, groundability), a full run on an **unseen corpus** (`tests/fixtures/it_helpdesk`, Markdown + text, never
used during development of the heuristics), and a full run against the flaky mock LLM. That run asserts the evidence
gate overrules the model's weather vote, the prompt repair strips unattached tools, invented topics are
rejected, and the judge's position bias is detected.

## Layout

```
forgeai/            intake · generator · evalgen · runtime · judge · optimizer · report · factory · llm · tools · retrieval · docs · text
forgeai/prompts/    every LLM prompt the factory uses (committed, as required)
demos/              briefs, synthetic source text, synthesize.py, SYNTHESIS_PROMPTS.md
runs/               complete artifacts of the demo runs
tests/              pytest suite, unseen fixture corpus, flaky mock LLM server, Streamlit stub
app.py              Streamlit web UI (factory + chat runner); forgeai/ui_helpers.py holds its testable logic
Dockerfile          container for Hugging Face Spaces / Render; see DEPLOY.md
```

## Known limitations

- Retrieval is lexical (BM25 + TF-IDF bigrams, optional fuzzy vocabulary). Synonyms the documents never use are the main residual failure, which is exactly what the edge-case evals measure.
- The answerability gate is a calibrated lexical threshold; out-of-scope questions that share names or places with the corpus can slip through.
- Offline-generated questions are template-like. LLM-generated ones are verified for fact presence and anchoring, not for naturalness.
- About 20 dev cases is a small sample: one case moves the dev score by about 5 points.
