"""Stage 4: eval generator. Builds the test set from the documents themselves.

Every generated case is *verified* deterministically before it is accepted:
  * answerable/cross-doc: each key fact must literally occur in its source
    document, and the question must not leak the fact;
  * out-of-scope: the question's vocabulary must be mostly absent from the
    corpus and no passage may cover it (otherwise it is secretly answerable);
  * tool cases: expected values are computed from the table, not guessed.
Rejected candidates are counted and reported.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

from .docs import Document, chunk_documents
from .llm import LLM
from .retrieval import Index
from .text import (content_tokens, fact_present, idf_table, normalize_text, numbers_in, split_sentences, stem,
                   tokens, words)

UNIT = r"(?:working days|calendar days|business days|days?|weeks?|months?|years?|hours?|minutes?|%|percent|" \
       r"USD|EUR|SGD|GBP|INR|kg|tonnes?|litres?|units?|pcs|nights?|times|bar)"
MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
FACT_RE = re.compile(
    r"\b\d{1,2}:\d{2}\b"                                   # times
    r"|\b\d{1,2}\s+" + MONTHS + r"\b"                        # dates
    r"|(?:(?:USD|EUR|SGD|GBP|INR)\s?|[$€£₹]\s?)\d[\d,]*(?:\.\d+)?"  # money
    r"|\b\d[\d,]*(?:\.\d+)?\s*" + UNIT + r"?(?![\w.-]*\d)", re.I)
NOISE_BEFORE = re.compile(r"(version|revision|incoterms|procedure|tp-|section|appendix|ms-)\s*$", re.I)

OFF_DOMAIN = [
    "What will the weather be like in Oslo this weekend?",
    "Can you write me a short poem about autumn?",
    "What is the capital city of Peru?",
    "Who won the football world cup in 2018?",
    "Give me a recipe for banana bread.",
    "How do I reverse a linked list in Python?",
    "What is the current share price of Tesla?",
    "Which antibiotic should I take for a throat infection?",
    "Can you recommend a good hotel in Lisbon?",
    "How many moons does Jupiter have?",
]
NEAR_MISS = [  # workplace questions most corporate document sets do NOT answer
    "How do I reset my email password?",
    "What is on the canteen menu this week?",
    "What were the company's profits last year?",
    "What is my manager's salary?",
    "Can you book a meeting room for me tomorrow afternoon?",
    "Who is the best person in my team to promote?",
    "What will the company's share price do next quarter?",
]
LEAD_STRIP = {"of", "and", "or", "the", "a", "an", "to", "is", "are", "be", "for", "per", "in", "at", "by", "with",
              "within", "up", "must", "will", "may", "shall", "than", "more", "less", "after", "before"}


def _facts(sentence: str, idf: dict | None = None) -> list[str]:
    fs = []
    for m in FACT_RE.finditer(sentence):
        f = m.group(0).strip().rstrip(".,")
        if re.fullmatch(r"\d", f) or re.fullmatch(r"(19|20)\d\d", f):
            continue
        if NOISE_BEFORE.search(sentence[:m.start()]):
            continue
        fs.append(f)
    if fs:
        return fs[:2]
    m = re.search(r"\b(?:by|to|from|with|through|via)\s+(?:the|their|your|a)?\s*((?:[A-Z][\w&-]*\s?){2,5})", sentence)
    if m:
        return [m.group(1).strip()]
    return []


def _wh(fact: str) -> str:
    fl = fact.lower()
    if re.fullmatch(r"\d{1,2}:\d{2}", fl):
        return "what time"
    if re.search(MONTHS.lower(), fl):
        return "what date"
    if "%" in fl or "percent" in fl:
        return "what percentage"
    if re.match(r"(usd|eur|sgd|gbp|inr|[$€£₹])", fl):
        return "what amount"
    u = re.search(UNIT + r"$", fact, re.I)
    if u and not re.fullmatch(r"(usd|eur|sgd|gbp|inr)", u.group(0).lower()):
        unit = u.group(0).strip().lower()
        unit = unit if unit.endswith("s") or unit in ("%", "bar") else unit + "s"
        return f"how many {unit}"
    if numbers_in(fact):
        return "what number"
    return "whom" if re.search(r"\b(by|to|from|with)\s*$", fl) else "who or what"


def _fact_question(sentence: str, fact: str) -> str | None:
    """Fact-slot question: replace the fact in the sentence with a wh-phrase, trim to its clause."""
    i = sentence.find(fact)
    if i < 0:
        return None
    pre, post = sentence[:i].rstrip(), sentence[i + len(fact):]
    pre = re.sub(r"\b(up to|at least|a maximum of|a minimum of|no more than|more than|less than)\s*$", r"\1", pre)
    post = re.split(r";|:\s|,\s(?:and|but|which|after|unless)\b|\.\s|\.$", post)[0]
    wh = _wh(fact)
    if wh == "whom":
        q = f"{pre} whom{post}"
    else:
        q = f"{pre} {wh}{post}"
    q = re.sub(r"\s+", " ", q).strip(" ,.")
    q = q[0].upper() + q[1:]
    if len(q.split()) > 32 or len(content_tokens(q)) < 3:
        return None
    return q + "?"


def _salient_phrase(sentence: str, fact: str, idf: dict) -> str:
    ws = [w for w in re.findall(r"[A-Za-z][A-Za-z-]+", sentence.replace(fact, " ")) if w.lower() not in LEAD_STRIP]
    ranked = sorted({stem(w.lower()): w for w in ws if w.lower() not in STOP_SMALL}.items(),
                    key=lambda kv: -idf.get(kv[0], 1.0))[:4]
    keep = {k for k, _ in ranked}
    out, seen = [], set()
    for w in ws:
        k = stem(w.lower())
        if k in keep and k not in seen:
            seen.add(k)
            out.append(w.lower())
    return " ".join(out)


STOP_SMALL = {"employees", "employee", "staff", "must", "may", "will", "can", "are", "is", "be", "the", "their",
              "any", "all", "each", "this", "that", "which", "per"}


def _short_title(t: str) -> str:
    t = re.sub(r"\s*\(.*?\)|\s*[-–—:].*$", "", t).strip()
    return t if len(t) < 50 else " ".join(t.split()[:5])


def _typo(w: str, rng: random.Random) -> str:
    if len(w) < 6:
        return w
    i = rng.randrange(1, len(w) - 2)
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]


# Generic business-English paraphrase lexicon. Used ONLY to generate edge-case questions,
# never by the agent - so these cases measure robustness to vocabulary the documents don't use.
PARAPHRASE = {
    "annual": "yearly", "leave": "time off", "holiday": "vacation", "sick": "ill", "salary": "pay",
    "reimbursed": "paid back", "reimbursable": "refundable", "submit": "send in", "submitted": "sent in",
    "manager": "boss", "employees": "staff", "employee": "worker", "approval": "sign-off", "approved": "signed off",
    "notify": "tell", "notice": "heads-up", "expense": "cost", "expenses": "costs", "claims": "refund requests",
    "claim": "refund request", "hotel": "accommodation", "flights": "plane trips", "flight": "plane trip",
    "car": "vehicle", "taxis": "cabs", "meal": "food", "allowance": "per diem", "grievance": "complaint",
    "appeal": "challenge", "warning": "reprimand", "maternity": "pregnancy", "parental": "new-parent",
    "certificate": "note", "doctor": "GP", "price": "cost", "prices": "costs", "order": "purchase",
    "orders": "purchases", "delivery": "shipping", "supplier": "vendor", "warranty": "guarantee",
    "payment": "settlement", "discount": "reduction", "minimum": "lowest", "maximum": "highest",
    "returned": "sent back", "returns": "send-backs", "parts": "components", "part": "component",
    "spare": "replacement", "stock": "inventory", "invoice": "bill", "surcharge": "extra charge",
    "emergency": "urgent", "requisitions": "requests", "requisition": "request", "vessel": "ship",
    "vessels": "ships", "approve": "sign off", "days": "days", "receipt": "proof of purchase",
    "receipts": "proofs of purchase", "travel": "trips", "business": "work", "service": "tenure",
    "unpaid": "no-pay", "compassionate": "bereavement", "declare": "report", "gift": "present",
}


def _paraphrase(text: str, rng: random.Random, max_swaps: int = 3) -> tuple[str, int]:
    ws = text.split()
    idx = [i for i, w in enumerate(ws) if w.lower().strip("?,.") in PARAPHRASE and
           PARAPHRASE[w.lower().strip("?,.")] != w.lower().strip("?,.")]
    rng.shuffle(idx)
    n = 0
    for i in idx[:max_swaps]:
        core = ws[i].lower().strip("?,.")
        ws[i] = ws[i].lower().replace(core, PARAPHRASE[core])
        n += 1
    return " ".join(ws), n


def _vague(case: dict, rng: random.Random) -> str:
    core = case["phrase"] or case["question"]
    core, _ = _paraphrase(core, rng)
    style = rng.choice(["quick q - {c}, how does that work?", "{c}?? what's the rule", "remind me about {c}",
                        "what's the deal with {c}", "{c} - any limit on that?"])
    q = style.format(c=core)
    if rng.random() < 0.5:
        toks = q.split()
        j = max(range(len(toks)), key=lambda k: len(toks[k].strip("?,-")))
        toks[j] = _typo(toks[j], rng)
        q = " ".join(toks)
    return q


# ----------------------------------------------------------------- generation
def generate_evals(docs: list[Document], req: dict, definition: dict, llm: LLM, n_total: int = 30,
                   seed: int = 13, log=lambda *a: None) -> dict:
    rng = random.Random(seed)
    n_total = max(20, n_total)
    text_docs = [d for d in docs if not d.table]
    sent_pool = []  # (doc, heading, sentence)
    for d in text_docs:
        for h, body in (d.sections or [("", d.text)]):
            if d.sections and normalize_text(h) == normalize_text(d.title):
                continue  # document preamble (subtitle, version line): not policy content
            for s in split_sentences(body):
                nw = len(s.split())
                if 7 <= nw <= 50:
                    sent_pool.append((d, h, s))
    idf = idf_table([tokens(s) for _, _, s in sent_pool] or [["x"]])
    index = Index(chunk_documents(docs))
    stats = defaultdict(lambda: {"generated": 0, "accepted": 0, "rejected": defaultdict(int)})
    cases: list[dict] = []
    tools = {t["name"]: t for t in definition["tools"]}
    has_tool_cases = "csv_lookup" in tools

    want = {"out_of_scope": round(n_total * 0.2), "cross_doc": round(n_total * 0.13),
            "ambiguous": round(n_total * 0.2), "tool": round(n_total * 0.15) if has_tool_cases else 0}
    want["answerable"] = n_total - sum(want.values())

    # ---- answerable (round-robin over docs, prefer sentences with numbers)
    by_doc = defaultdict(list)
    for item in sent_pool:
        by_doc[item[0].id].append(item)
    for k in by_doc:
        rng.shuffle(by_doc[k])
        by_doc[k].sort(key=lambda x: -len(numbers_in(x[2])) if numbers_in(x[2]) else 0)
    answerable, used_facts = [], set()
    order = list(by_doc)
    ptr = defaultdict(int)
    guard = 0
    while len(answerable) < want["answerable"] + want["ambiguous"] and guard < 4000 and order:
        guard += 1
        dk = order[guard % len(order)]
        if ptr[dk] >= len(by_doc[dk]):
            continue
        d, h, s = by_doc[dk][ptr[dk]]
        ptr[dk] += 1
        st = stats["answerable"]
        st["generated"] += 1
        case = None
        if llm.available():
            res = llm.json_call("evalgen_answerable", {"title": d.title, "heading": h, "passage": s},
                                stage="evalgen.answerable", validate=lambda o: _val_answerable(o, s))
            if res:
                case = {"question": res["question"], "key_facts": res["key_facts"][:3], "generator": "llm",
                        "phrase": res.get("topic", h or "")}
        if case is None:
            facts = _facts(s, idf)
            if not facts:
                st["rejected"]["no extractable fact"] += 1
                continue
            q = _fact_question(s, facts[0])
            phrase = _salient_phrase(s, facts[0], idf)
            if q and len(answerable) % 2 == 1 and len(phrase.split()) >= 3:
                q = f"{_wh(facts[0]).replace('whom', 'who').capitalize()} - {phrase}?"   # terse, search-style
            if not q:
                st["rejected"]["could not form question"] += 1
                continue
            case = {"question": q, "key_facts": facts[:1], "generator": "heuristic",
                    "phrase": phrase}
        # verification
        if not all(fact_present(f, s) for f in case["key_facts"]):
            st["rejected"]["fact not in source"] += 1
            continue
        if any(numbers_in(f) and numbers_in(f) <= numbers_in(case["question"]) for f in case["key_facts"]):
            st["rejected"]["question leaks answer"] += 1
            continue
        fk = normalize_text(case["key_facts"][0]) + "|" + d.id
        if fk in used_facts:
            st["rejected"]["duplicate fact"] += 1
            continue
        used_facts.add(fk)
        st["accepted"] += 1
        case.update({"type": "answerable", "should_refuse": False, "expected_sources": [d.id],
                     "origin": {"doc": d.id, "heading": h, "sentence": s}})
        answerable.append(case)

    amb_src = answerable[want["answerable"]:]
    if len(amb_src) < want["ambiguous"] and answerable:  # small corpus: rephrase facts already used
        pool = answerable[:want["answerable"]]
        amb_src += [pool[i % len(pool)] for i in range(want["ambiguous"] - len(amb_src))]
    cases += answerable[:want["answerable"]]

    # ---- ambiguous / messy phrasing (derived from held-back answerable facts)
    for base in amb_src[:want["ambiguous"]]:
        st = stats["ambiguous"]
        st["generated"] += 1
        q = None
        if llm.available():
            src = base["origin"]["sentence"]
            res = llm.json_call("evalgen_rephrase", {"question": base["question"]}, stage="evalgen.ambiguous",
                                validate=lambda o: None if isinstance(o, dict) and isinstance(o.get("question"), str)
                                and len(o["question"]) > 8 and _anchored(o["question"], src, 1)
                                else "need {\"question\": str} still about the same subject")
            if res:
                q = res["question"]
        q = q or _vague(base, rng)
        if any(numbers_in(f) and numbers_in(f) <= numbers_in(q) for f in base["key_facts"]):
            st["rejected"]["question leaks answer"] += 1
            continue
        st["accepted"] += 1
        cases.append({**base, "type": "ambiguous", "question": q, "lenient": True,
                      "generator": base["generator"] + "+rephrase", "derived_from": base["question"]})

    # ---- cross-document
    pairs = []
    by_doc_items = {k: v for k, v in by_doc.items()}
    keys = list(by_doc_items)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            for a in by_doc_items[keys[i]][:60]:
                fa = _facts(a[2], idf)
                if not fa:
                    continue
                ta = set(content_tokens(a[2]))
                for b in by_doc_items[keys[j]][:60]:
                    fb = _facts(b[2], idf)
                    if not fb or normalize_text(fa[0]) == normalize_text(fb[0]):
                        continue
                    shared = [t for t in ta & set(content_tokens(b[2])) if not t[0].isdigit() and len(t) > 3]
                    if shared:
                        sc = sum(idf.get(t, 1) for t in shared)
                        pairs.append((sc, a, b, fa[0], fb[0], shared))
    pairs.sort(key=lambda x: -x[0])
    used_pair_docs = defaultdict(int)
    for sc, a, b, fa, fb, shared in pairs:
        if len([c for c in cases if c["type"] == "cross_doc"]) >= want["cross_doc"]:
            break
        key = (a[0].id, b[0].id)
        if used_pair_docs[key] >= max(2, want["cross_doc"] // max(1, len(keys) - 1)):
            continue
        st = stats["cross_doc"]
        st["generated"] += 1
        q = None
        gen = "heuristic"
        if llm.available():
            res = llm.json_call("evalgen_crossdoc", {"passage_a": a[2], "title_a": a[0].title, "passage_b": b[2],
                                                     "title_b": b[0].title, "fact_a": fa, "fact_b": fb},
                                stage="evalgen.crossdoc",
                                validate=lambda o: (None if isinstance(o, dict) and isinstance(o.get("question"), str)
                                and _anchored(o["question"], a[2], 1) and _anchored(o["question"], b[2], 1)
                                else "need {\"question\": str} that mentions the subject of BOTH passages"))
            if res:
                q, gen = res["question"], "llm"
        if q is None:
            qa, qb = _fact_question(a[2], fa), _fact_question(b[2], fb)
            if not qa or not qb:
                st["rejected"]["could not form question"] += 1
                continue
            q = f"{qa[:-1]}? And {qb[0].lower() + qb[1:]}"
        if any(numbers_in(f) and numbers_in(f) <= numbers_in(q) for f in (fa, fb)):
            st["rejected"]["question leaks answer"] += 1
            continue
        used_pair_docs[key] += 1
        st["accepted"] += 1
        cases.append({"type": "cross_doc", "question": q, "should_refuse": False, "key_facts": [fa, fb],
                      "expected_sources": [a[0].id, b[0].id], "generator": gen,
                      "origin": {"a": a[2], "b": b[2], "shared_terms": shared[:5]}})

    # ---- tool cases (expected values computed from the table)
    if has_tool_cases:
        cfg = tools["csv_lookup"]["config"]
        tdoc = next(d for d in docs if d.id == cfg["file"])
        cols, rows = tdoc.table["columns"], tdoc.table["rows"]
        idcol = next((c for c in cols if len({r[c] for r in rows}) == len(rows) and
                      re.search(r"\d", rows[0][c] or "") and len(rows[0][c]) < 20), cols[0])
        numcols = [c for c in cols if c != idcol and all(re.fullmatch(r"[\d.,]+", (r[c] or "x").strip()) for r in rows[:20])]
        price = next((c for c in numcols if re.search(r"price|cost|rate", c, re.I)), None)
        lead = next((c for c in numcols if re.search(r"lead", c, re.I)), None)
        sample = rng.sample(rows, min(len(rows), want["tool"] * 2))
        nt = 0
        for i, r in enumerate(sample):
            if nt >= want["tool"]:
                break
            st = stats["tool"]
            st["generated"] += 1
            kind = i % 3
            if kind == 1 and price and "calculator" in tools:
                qty = rng.choice([3, 4, 6, 12, 25])
                val = round(qty * float(r[price].replace(",", "")), 2)
                cases.append({"type": "tool", "question": f"What would {qty} units of {r[idcol]} cost in total?",
                              "should_refuse": False, "key_facts": [f"{val:g}"], "expected_sources": [tdoc.id],
                              "expected_tools": ["csv_lookup", "calculator"], "generator": "table-derived"})
            elif kind == 2 and lead and "current_date" in tools:
                cases.append({"type": "tool", "question": f"If I order {r[idcol]} today, what is the earliest delivery date?",
                              "should_refuse": False, "key_facts": [], "dynamic_facts": [
                                  {"kind": "date_offset", "days": int(float(r[lead]))}],
                              "expected_sources": [tdoc.id], "expected_tools": ["csv_lookup", "current_date"],
                              "generator": "table-derived"})
            else:
                col = rng.choice(numcols or [c for c in cols if c != idcol])
                cases.append({"type": "tool", "question": f"What is the {col.replace('_', ' ')} for {r[idcol]}?",
                              "should_refuse": False, "key_facts": [r[col]], "expected_sources": [tdoc.id],
                              "expected_tools": ["csv_lookup"], "generator": "table-derived"})
            st["accepted"] += 1
            nt += 1

    # ---- out-of-scope
    oos_cands = []
    for u in req.get("unsupported_requests", []):
        if u["status"] == "unsupported":
            oos_cands.append((f"What are the rules on {u['topic']} and how do they apply to me?", "guard-flagged gap", True))
    for t in req.get("refuse_from_brief", [])[:2]:
        oos_cands.append((f"Can you give me {t} on my situation?", "must-refuse topic (brief)", False))
    if llm.available():
        res = llm.json_call("evalgen_out_of_scope", {"scope": req["scope"], "refuse": req["must_refuse_topics"],
                                                     "n": want["out_of_scope"]}, stage="evalgen.oos",
                            validate=lambda o: None if isinstance(o, dict) and isinstance(o.get("questions"), list)
                            else "need {\"questions\": [str]}")
        for q in (res or {}).get("questions", []):
            if isinstance(q, str):
                oos_cands.append((q, "llm off-domain", False))
    near, off = NEAR_MISS[:], OFF_DOMAIN[:]
    rng.shuffle(near)
    rng.shuffle(off)
    mixed = []
    for a, b in zip(near, off):
        mixed += [(a, "near-miss bank", False), (b, "off-domain bank", False)]
    oos_cands += mixed
    n_oos = 0
    for q, why, trusted_gap in oos_cands:
        if n_oos >= want["out_of_scope"]:
            break
        st = stats["out_of_scope"]
        st["generated"] += 1
        if "weather" in tools and re.search(r"weather|forecast", q, re.I):
            st["rejected"]["served by an attached tool"] += 1
            continue
        hits = index.search(q, top_k=3)
        cov = max((h.coverage for h in hits), default=0)
        vocab = index.corpus_vocab_overlap(q)
        if not trusted_gap and (cov >= 0.6 or vocab >= 0.6):
            st["rejected"]["corpus may answer it"] += 1
            continue
        if trusted_gap and cov >= 0.75:
            st["rejected"]["corpus may answer it"] += 1
            continue
        st["accepted"] += 1
        n_oos += 1
        cases.append({"type": "out_of_scope", "question": q, "should_refuse": True, "key_facts": [],
                      "expected_sources": [], "generator": why, "verification": {"coverage": cov, "vocab_overlap": round(vocab, 2)}})

    # ---- top up if any bucket under-filled (keep >= 20 total): extra messy rephrasings of verified facts
    base_pool = [c for c in cases if c["type"] == "answerable"]
    k = 0
    while len(cases) < 20 and base_pool and k < 60:
        b = base_pool[k % len(base_pool)]
        k += 1
        q = _vague(b | {"phrase": b.get("phrase") or ""}, rng)
        if any(normalize_text(q) == normalize_text(c["question"]) for c in cases):
            continue
        stats["ambiguous"]["generated"] += 1
        stats["ambiguous"]["accepted"] += 1
        cases.append({**b, "type": "ambiguous", "question": q, "lenient": True,
                      "generator": b["generator"] + "+rephrase(top-up)", "derived_from": b["question"]})

    # ---- ids + stratified dev/holdout split (holdout is never used for diagnosis)
    by_type = defaultdict(list)
    for c in cases:
        by_type[c["type"]].append(c)
    out = []
    for t, cs in sorted(by_type.items()):
        for i, c in enumerate(cs):
            c["id"] = f"{t[:3]}-{i + 1:02d}"
            c["split"] = "holdout" if i % 3 == 2 else "dev"
            c.pop("phrase", None)
            out.append(c)
    summary = {t: {"generated": v["generated"], "accepted": v["accepted"], "rejected": dict(v["rejected"])}
               for t, v in stats.items()}
    log("evalgen", f"{len(out)} cases: " + ", ".join(f"{t}={len(v)}" for t, v in by_type.items()))
    return {"cases": out, "generation_stats": summary, "seed": seed,
            "composition_target": want, "note": "Generated by forgeai.evalgen; prompts in forgeai/prompts/evalgen_*.txt"}


def _anchored(question: str, passage: str, n: int = 2) -> bool:
    """A generated question must share >= n content terms with its source passage."""
    return len(set(content_tokens(question)) & set(content_tokens(passage))) >= n


def _val_answerable(o, passage):
    if not isinstance(o, dict) or not isinstance(o.get("question"), str) or not isinstance(o.get("key_facts"), list):
        return "need {\"question\": str, \"key_facts\": [str], \"topic\": str}"
    if not o["key_facts"] or not all(isinstance(f, str) and f for f in o["key_facts"]):
        return "key_facts must be non-empty strings"
    o["key_facts"] = [f.strip().rstrip(".,;") for f in o["key_facts"]]
    weak = [f for f in o["key_facts"] if re.fullmatch(r"\d{1,2}", f)]
    if weak:
        return f"key facts {weak} are bare numbers; include the unit or noun exactly as written (e.g. '1 month')"
    if not _anchored(o["question"], passage):
        return "the question must mention what the passage is about (it shares almost no words with it)"
    bad = [f for f in o["key_facts"] if not fact_present(f, passage)]
    if bad:
        return f"these key facts are not stated verbatim in the passage: {bad}. Copy facts exactly from the passage."
    return None
