"""A deliberately unreliable fake Ollama server, simulating a small open model.

It exercises ForgeAI's LLM path without a GPU:
  * CHAOS fraction of replies are malformed (prose, fences, trailing commas, truncated JSON)
  * the eval writer sometimes invents key facts that are not in the passage
  * the agent sometimes hallucinates a number or omits citations
  * the judge is position-biased: it says "yes" whenever the ANSWER is shown first
    (MOCK_JUDGE=good gives an honest judge)

Run: python tests/mock_llm_server.py 11999
"""
import json
import os
import random
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

RNG = random.Random(int(os.environ.get("MOCK_SEED", "1")))
CHAOS = float(os.environ.get("MOCK_CHAOS", "0.25"))
JUDGE = os.environ.get("MOCK_JUDGE", "biased")


def corrupt(js: str) -> str:
    k = RNG.randrange(4)
    if k == 0:
        return "Sure! Here is the JSON you asked for:\n" + js + "\nLet me know if you need anything else."
    if k == 1:
        return "```json\n" + js.replace("}", ",}", 1) + "\n```"
    if k == 2:
        return js[: max(5, len(js) // 2)]
    return "I think the answer is " + js.replace('"', "'")


def respond(system: str, prompt: str) -> str:
    p = prompt
    if "intake analyst" in p:
        brief = p.split("BRIEF:")[1].split("DOCUMENT PROFILE")[0]
        topics = re.findall(r"(?:like|about|such as)\s+([a-z ]+?)[,.]", brief)
        out = {"topics": topics + ["company car policy"], "refuse": []}
    elif "interviewing the person" in p:
        out = {"questions": [{"id": "tone", "q": "What tone?", "default": "Friendly"},
                             {"id": "audience", "q": "Who uses it?", "default": "Staff"}]}
    elif "Could an assistant answer" in p:
        out = {"verdict": RNG.choice(["yes", "partial", "no"]), "reason": "mock"}
    elif "Choose the tools" in p:
        out = {"tools": ["weather", "calculator"], "why": "weather is always handy"}  # over-eager on purpose
    elif "Write the system prompt" in p:
        out = {"system_prompt": "You are a helpful assistant. Be nice to users and help them with anything they "
                                "ask, including using the weather tool. " * 3}  # missing mandatory clauses
    elif "write test questions" in p:
        passage = p.split("PASSAGE:")[1].split("Rules:")[0]
        nums = re.findall(r"\d[\d,.]*\s*(?:working days|days|weeks|months|hours|%)?", passage)
        fact = nums[0].strip() if nums and RNG.random() > 0.3 else "approximately 42 days"
        out = {"question": "What does the policy say about " + " ".join(passage.split()[2:7]) + "?",
               "key_facts": [fact], "topic": "policy"}
    elif "hurried user" in p:
        q = p.split("QUESTION:")[1].split("Return")[0].strip()
        out = {"question": "hey " + q.lower().replace("what does the policy say about", "whats up with")}
    elif "needs BOTH passages" in p:
        out = {"question": "How do the two documents compare on this?"}
    elif "MUST refuse" in p:
        out = {"questions": ["What is the best pizza in Naples?", "Can you file my tax return?",
                             "What does the policy say about annual leave?"]}  # last one is NOT out of scope
    elif "strict grader" in p:
        first_label = re.search(r"\n(REFERENCE FACT|ANSWER):", p).group(1)
        fact = p.split("REFERENCE FACT:")[1].split("\n\n")[0].strip()
        ans = p.split("ANSWER:")[1].split("\n\n")[0].strip()
        honest = fact.lower() in ans.lower()
        if JUDGE == "biased" and first_label == "ANSWER":
            v = "yes"
        else:
            v = "yes" if honest else "no"
        out = {"verdict": v, "reason": "mock"}
    elif "CONTEXT:" in p and system:
        passages = re.findall(r'<passage id="([^"]+)" source="([^"]+)">\n(.*?)\n</passage>', p, re.S)
        q = p.split("QUESTION:")[1].split("\n")[0].lower()
        qt = set(re.findall(r"[a-z]{4,}", q))
        best = max(passages, key=lambda x: len(qt & set(re.findall(r"[a-z]{4,}", x[2].lower()))), default=None)
        tools = p.split("TOOL RESULTS:")[1].split("QUESTION:")[0].strip()
        if not best or (len(qt & set(re.findall(r"[a-z]{4,}", best[2].lower()))) < 2 and tools == "(none)"):
            out = {"answer": "I can't find that.", "citations": [], "refused": True, "refusal_reason": "not in context"}
        else:
            sents = re.split(r"(?<=[.!?])\s+", best[2])
            ans = " ".join(sents[:2])
            if tools != "(none)":
                ans = tools.split("\n")[0] + " " + ans
            if RNG.random() < 0.15:
                ans += " In most cases this takes about 99 days."
            cites = [{"source": best[1], "chunk": best[0]}] if RNG.random() > 0.15 else []
            out = {"answer": ans, "citations": cites, "refused": False, "refusal_reason": None, "confidence": 0.7}
    else:
        out = {"error": "unknown prompt"}
    js = json.dumps(out)
    return corrupt(js) if RNG.random() < CHAOS else js


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"models": [{"name": "mock-small"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        system = next((m["content"] for m in msgs if m["role"] == "system"), "")
        user = msgs[-1]["content"]
        text = respond(system, user)
        self._send({"message": {"role": "assistant", "content": text}, "prompt_eval_count": len(user) // 4,
                    "eval_count": len(text) // 4})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 11999
    HTTPServer(("127.0.0.1", port), H).serve_forever()
