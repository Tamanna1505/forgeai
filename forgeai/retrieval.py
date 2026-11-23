"""Hybrid lexical retrieval (BM25 + TF-IDF cosine) with an absolute relevance gate.

Ranking uses a hybrid score. The *gate* that decides "is this answerable from the
documents at all" uses idf-weighted query-term coverage, which is on an absolute
0..1 scale and therefore calibratable (the optimizer tunes it).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .docs import Chunk
from .text import content_tokens, idf_table, stem, tokens


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float


class Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.toks = [tokens(f"{c.title} {c.heading} {c.text}") for c in chunks]
        self.tf = [Counter(t) for t in self.toks]
        self.sets = [set(t) for t in self.toks]
        self.lens = [len(t) for t in self.toks]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        self.idf = idf_table(self.toks)
        self.max_idf = max(self.idf.values()) if self.idf else 1.0
        self._tfidf = None
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vec = TfidfVectorizer(tokenizer=lambda s: tokens(s), lowercase=False, token_pattern=None,
                                        ngram_range=(1, 2), sublinear_tf=True)
            self._tfidf = self._vec.fit_transform([f"{c.heading} {c.text}" for c in chunks]) if chunks else None
        except Exception:
            self._tfidf = None

    def _bm25(self, q: list[str], i: int) -> float:
        s, tf, L = 0.0, self.tf[i], self.lens[i]
        for t in q:
            f = tf.get(t, 0)
            if f:
                s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
        return s

    def coverage(self, groups: list[set[str]], i: int) -> float:
        """idf-weighted fraction of query term-groups (term + synonyms) present in chunk i."""
        if not groups:
            return 0.0
        tot = hit = 0.0
        for g in groups:
            w = max(self.idf.get(t, self.max_idf) for t in g)  # unseen terms weigh max: they hurt coverage
            tot += w
            if g & self.sets[i]:
                hit += w
        return hit / tot if tot else 0.0

    def search(self, query: str, top_k: int = 4, alpha: float = 0.6,
               expansions: dict[str, list[str]] | None = None) -> list[Hit]:
        if not self.chunks:
            return []
        q = content_tokens(query) or tokens(query)
        groups = []
        exp = {stem(k.lower()): [stem(x.lower()) for x in v] for k, v in (expansions or {}).items()}
        for t in dict.fromkeys(q):
            groups.append({t, *exp.get(t, [])})
        flat = [t for g in groups for t in g]
        bm = [self._bm25(flat, i) for i in range(len(self.chunks))]
        mx = max(bm) or 1.0
        cos = [0.0] * len(self.chunks)
        if self._tfidf is not None:
            try:
                qv = self._vec.transform([" ".join(flat)])
                cos = (self._tfidf @ qv.T).toarray().ravel().tolist()
            except Exception:
                pass
        scored = []
        for i in range(len(self.chunks)):
            s = alpha * (bm[i] / mx) + (1 - alpha) * cos[i]
            scored.append((s, i))
        scored.sort(reverse=True)
        return [Hit(self.chunks[i], round(s, 4), round(self.coverage(groups, i), 4)) for s, i in scored[:top_k]
                if s > 0]

    def corpus_vocab_overlap(self, text: str) -> float:
        """Fraction of the text's content terms that exist anywhere in the corpus."""
        q = set(content_tokens(text))
        if not q:
            return 0.0
        vocab = set(self.idf)
        return len(q & vocab) / len(q)
