"""Document loading, profiling and chunking."""
from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .text import split_sentences, tokens, words

SUPPORTED = {".pdf", ".txt", ".md", ".csv", ".docx", ".html", ".htm", ".json"}


@dataclass
class Document:
    id: str
    path: str
    title: str
    kind: str
    text: str
    sections: list = field(default_factory=list)  # [(heading, body)]
    table: dict | None = None  # for csv: {"columns": [...], "rows": [dict]}
    sha256: str = ""

    @property
    def n_words(self) -> int:
        return len(words(self.text))


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    heading: str
    text: str

    def display(self) -> str:
        h = f" > {self.heading}" if self.heading else ""
        return f"[{self.doc_id}{h}] {self.text}"


def _read_pdf(p: Path) -> str:
    try:
        from pypdf import PdfReader
        txt = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
        if len(txt.strip()) > 50:
            return txt
    except Exception:
        pass
    try:
        import pdfplumber
        with pdfplumber.open(str(p)) as pdf:
            return "\n".join((pg.extract_text() or "") for pg in pdf.pages)
    except Exception:
        return ""


def _read_docx(p: Path) -> str:
    with zipfile.ZipFile(p) as z:
        xml = z.read("word/document.xml").decode("utf8", "ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", "", xml)


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 80 or len(s.split()) > 10:
        return False
    if s.startswith("#"):
        return True
    if s.endswith((".", ",", ";", ":")) and not re.match(r"^\d+(\.\d+)*\.?\s", s):
        return False
    if re.match(r"^(section|part|article|chapter)\s+\d+", s, re.I):
        return True
    if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", s):
        return True
    if s.isupper() and len(s) > 3:
        return True
    ws = [w for w in s.split() if w[0].isalpha()]
    if ws and sum(w[0].isupper() for w in ws) / len(ws) >= 0.75 and len(ws) <= 8:
        return True
    return False


def _sections(text: str) -> list:
    lines = [l.rstrip() for l in text.splitlines()]
    secs, head, buf = [], "", []
    for l in lines:
        if _looks_like_heading(l):
            if buf:
                secs.append((head, " ".join(buf).strip()))
                buf = []
            head = l.strip().lstrip("#").strip()
        elif l.strip():
            buf.append(l.strip())
    if buf:
        secs.append((head, " ".join(buf).strip()))
    # merge headings with empty bodies into the next one
    return [(h, b) for h, b in secs if b]


def load_folder(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    docs = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED or p.name.startswith("."):
            continue
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        ext = p.suffix.lower()
        table = None
        if ext == ".pdf":
            text = _read_pdf(p)
        elif ext == ".docx":
            text = _read_docx(p)
        elif ext == ".csv":
            dec = raw.decode("utf8", "ignore")
            rows = list(csv.DictReader(io.StringIO(dec)))
            cols = list(rows[0].keys()) if rows else []
            table = {"columns": cols, "rows": rows}
            text = "\n".join("; ".join(f"{c}: {r.get(c, '')}" for c in cols) for r in rows)
        elif ext in (".html", ".htm"):
            text = re.sub(r"<[^>]+>", " ", raw.decode("utf8", "ignore"))
        else:
            text = raw.decode("utf8", "ignore")
        text = text.replace("\r", "")
        title = p.stem.replace("_", " ").replace("-", " ").strip().title()
        first = next((l.strip() for l in text.splitlines() if l.strip()), "")
        if ext != ".csv" and first and len(first) < 90 and _looks_like_heading(first):
            title = first.lstrip("#").strip()
        rel = str(p.relative_to(folder))
        docs.append(Document(id=rel, path=str(p), title=title, kind=ext.lstrip("."), text=text,
                             sections=_sections(text) if ext != ".csv" else [], table=table, sha256=sha))
    return docs


def profile(docs: list[Document]) -> dict:
    from collections import Counter
    c = Counter()
    for d in docs:
        c.update(t for t in tokens(d.text) if not t[0].isdigit() and len(t) > 3)
    return {
        "n_documents": len(docs),
        "documents": [
            {"id": d.id, "title": d.title, "kind": d.kind, "words": d.n_words,
             "headings": [h for h, _ in d.sections if h][:25],
             "csv_columns": d.table["columns"] if d.table else None,
             "csv_rows": len(d.table["rows"]) if d.table else None}
            for d in docs],
        "top_terms": [t for t, _ in c.most_common(40)],
    }


def chunk_documents(docs: list[Document], strategy: str = "section", size: int = 120, overlap: int = 30,
                    csv_rows_per_chunk: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in docs:
        if d.table:
            rows, cols = d.table["rows"], d.table["columns"]
            for i in range(0, len(rows), csv_rows_per_chunk):
                grp = rows[i:i + csv_rows_per_chunk]
                txt = " || ".join("; ".join(f"{c}: {r.get(c, '')}" for c in cols) for r in grp)
                chunks.append(Chunk(f"{d.id}#r{i}", d.id, d.title, "row", txt))
            continue
        units = d.sections if (strategy == "section" and d.sections) else [("", d.text)]
        n = 0
        for head, body in units:
            sents = split_sentences(body)
            buf, buf_words = [], 0
            i = 0
            while i < len(sents):
                s = sents[i]
                sw = len(s.split())
                if buf and buf_words + sw > size:
                    chunks.append(Chunk(f"{d.id}#c{n}", d.id, d.title, head, " ".join(buf)))
                    n += 1
                    # sentence-aligned overlap
                    keep, kw = [], 0
                    for prev in reversed(buf):
                        if kw + len(prev.split()) > overlap:
                            break
                        keep.insert(0, prev)
                        kw += len(prev.split())
                    buf, buf_words = keep, kw
                buf.append(s)
                buf_words += sw
                i += 1
            if buf:
                chunks.append(Chunk(f"{d.id}#c{n}", d.id, d.title, head, " ".join(buf)))
                n += 1
    return chunks
