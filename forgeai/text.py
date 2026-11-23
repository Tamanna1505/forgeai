"""Small, dependency-free text utilities shared by every stage.

Everything here is deterministic. The factory leans on these for the checks
that must not depend on a (possibly lying) language model.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = set("""
a about above after again against all also am an and any are aren't as at be because been before being below
between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few
for from further get gets got had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out over own same shan't she
she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then there
there's these they they'd they'll they're they've this those through to too under until up very was wasn't we
we'd we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's
with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves will shall may might must
please tell know want need like just per via etc e.g i.e us also within whether whose
""".split())

# Words that carry little topical meaning in questions.
QUESTION_FILLER = set("""
what which how many much does do is are say says said policy policies document documents according rule rules
section explain describe give list mention mentioned state states stated happen happens apply applies applicable
anything something someone thing things kind sort deal regarding about can could should would i me my we our
""".split())

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-']*|\d+(?:[.,]\d+)*%?")
_NUM = re.compile(r"(?<![A-Za-z])[-+]?\$?\d+(?:[.,]\d+)*(?:%|[a-zA-Z]{0,3})?")


def stem(w: str) -> str:
    """Very light suffix stripper: enough to match leave/leaves, claim/claims/claimed."""
    w = w.lower().strip("'")
    if len(w) <= 3 or w[0].isdigit():
        return w
    for suf in ("ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[: -len(suf)]
            if suf == "ies":
                base += "y"
            if suf in ("ing", "ings", "ed") and len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]  # shipping -> ship, planned -> plan
            return base
    return w


def words(text: str) -> list[str]:
    return [m.group(0) for m in _WORD.finditer(text or "")]


def tokens(text: str, drop_stop: bool = True) -> list[str]:
    out = []
    for w in words(text):
        lw = w.lower()
        if drop_stop and lw in STOPWORDS:
            continue
        out.append(stem(lw))
    return out


def content_tokens(text: str) -> list[str]:
    """Tokens with stopwords *and* question filler removed."""
    return [t for t in tokens(text) if t not in {stem(x) for x in QUESTION_FILLER}]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"'])|\s+(?=\(?[a-z]\)\s)|\s+(?=•)|\s+(?=- [A-Z])", text)
    return [p.strip(" •-") for p in parts if len(p.strip(" •-")) > 2]


def normalize_number(s: str) -> str | None:
    s = s.strip().lower().replace("$", "").replace(",", "")
    m = re.match(r"^[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        v = float(m.group(0))
    except ValueError:
        return None
    return ("%g" % v)


def numbers_in(text: str) -> set[str]:
    out = set()
    for m in _NUM.finditer(text or ""):
        n = normalize_number(m.group(0))
        if n is not None:
            out.add(n)
    return out


def normalize_text(s: str) -> str:
    s = (s or "").lower()
    s = s.replace("’", "'").replace("–", "-").replace("—", "-")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"[^a-z0-9%.\-/ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fact_present(fact: str, text: str, token_recall: float = 0.75) -> bool:
    """Deterministic fact matcher.

    * Every number in the fact must appear (normalised) in the text.
    * Non-numeric content words must be recalled at >= token_recall.
    """
    if not fact:
        return False
    nf, nt = normalize_text(fact), normalize_text(text)
    if nf and nf in nt:
        return True
    fnums = numbers_in(fact)
    if fnums and not fnums.issubset(numbers_in(text)):
        return False
    ftoks = [t for t in tokens(fact) if not t[0].isdigit()]
    if not ftoks:
        return bool(fnums)
    ttoks = set(tokens(text))
    hit = sum(1 for t in ftoks if t in ttoks)
    return hit / len(ftoks) >= token_recall


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap_ratio(a_tokens: list[str], b_tokens: set[str]) -> float:
    if not a_tokens:
        return 0.0
    return sum(1 for t in a_tokens if t in b_tokens) / len(a_tokens)


def idf_table(docs_tokens: list[list[str]]) -> dict[str, float]:
    n = len(docs_tokens)
    df = Counter()
    for d in docs_tokens:
        df.update(set(d))
    return {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}


def estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def slug(s: str, n: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")
    return s[:n] or "item"
