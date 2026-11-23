"""ForgeAI CLI.

  python -m forgeai build  --brief brief.txt --docs folder/ --out runs/x [--backend ollama --model qwen2.5:3b]
  python -m forgeai chat   runs/x/agent.json [--backend ollama --model ...]
  python -m forgeai ask    runs/x/agent.json "question"
  python -m forgeai regress --run runs/x --docs new_folder/ --out runs/x_v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .factory import build, regress
from .llm import LLM
from .runtime import Agent, chat_cli


def _backend_args(p):
    p.add_argument("--backend", default="offline", choices=["offline", "ollama", "openai"])
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forgeai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="brief + documents -> tested agent")
    b.add_argument("--brief", required=True, help="path to a text file, or the brief itself in quotes")
    b.add_argument("--docs", required=True)
    b.add_argument("--out", required=True)
    _backend_args(b)
    b.add_argument("--agent-model", default=None)
    b.add_argument("--judge-model", default=None, help="use a different model to judge (self-preference defence)")
    b.add_argument("--interactive", action="store_true", help="ask clarifying questions on the CLI")
    b.add_argument("--answers", default=None, help="JSON file of answers keyed by question id")
    b.add_argument("--approve", action="store_true", help="human checkpoint on requirements")
    b.add_argument("--n-evals", type=int, default=30)
    b.add_argument("--max-iter", type=int, default=3)
    b.add_argument("--max-tokens", type=int, default=None, help="token budget for the whole run")
    b.add_argument("--max-seconds", type=float, default=None)
    b.add_argument("--min-gain", type=float, default=0.0, help="stop when an iteration improves dev by <= this")
    b.add_argument("--no-tournament", action="store_true")
    b.add_argument("--seed", type=int, default=13)
    c = sub.add_parser("chat", help="chat with any produced agent definition")
    c.add_argument("definition")
    c.add_argument("--trace", action="store_true")
    _backend_args(c)
    a = sub.add_parser("ask", help="one-shot question, prints the JSON contract")
    a.add_argument("definition")
    a.add_argument("question")
    _backend_args(a)
    r = sub.add_parser("regress", help="documents changed: re-run old evals against regenerated agent")
    r.add_argument("--run", required=True)
    r.add_argument("--docs", required=True)
    r.add_argument("--out", required=True)
    _backend_args(r)
    args = ap.parse_args(argv)

    if args.cmd == "build":
        brief = Path(args.brief).read_text() if Path(args.brief).exists() else args.brief
        answers = json.loads(Path(args.answers).read_text()) if args.answers else None
        mode = "interactive" if args.interactive else ("file" if answers else "unattended")
        build(brief, args.docs, args.out, backend=args.backend, model=args.model, base_url=args.base_url,
              agent_model=args.agent_model, judge_model=args.judge_model, interview=mode, answers=answers,
              n_evals=args.n_evals, max_iter=args.max_iter, max_tokens=args.max_tokens,
              max_seconds=args.max_seconds, min_gain=args.min_gain, approve=args.approve,
              tournament=not args.no_tournament, seed=args.seed)
        print(f"\nAgent: {args.out}/agent.json\nReport: {args.out}/report.md")
    elif args.cmd in ("chat", "ask"):
        llm = LLM(args.backend, args.model, args.base_url, role="agent", temperature=0.0)
        if args.cmd == "chat":
            chat_cli(args.definition, llm, show_trace=args.trace)
        else:
            out = Agent.load(args.definition, llm).answer(args.question)
            out["trace"].pop("context", None)
            print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "regress":
        res = regress(args.run, args.docs, args.out, backend=args.backend, model=args.model, base_url=args.base_url)
        print(json.dumps(res["scorecard"], indent=2))
        print(f"\nRegression report: {args.out}/regression.md")


if __name__ == "__main__":
    sys.exit(main())
