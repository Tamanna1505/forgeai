"""Tool registry. Each tool declares *evidence rules* the factory must satisfy
before attaching it, so tool selection is auditable rather than vibes."""
from __future__ import annotations

import ast
import csv
import datetime as dt
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .text import fact_present, normalize_text, tokens


@dataclass
class ToolSpec:
    name: str
    description: str
    args: dict
    brief_signals: list[str]  # phrases in brief/requirements that justify the tool
    needs_csv: bool = False
    fn: Callable | None = field(default=None, repr=False)


# ------------------------------------------------------------- implementations
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv}


def calculator(expression: str, **_) -> dict:
    expr = expression.replace("×", "*").replace("x", "*") if re.fullmatch(r"[\d\s.x×+\-*/()%]+", expression) else expression
    expr = expr.replace(",", "")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 10:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    try:
        v = ev(ast.parse(expr, mode="eval"))
        v = round(v, 6)
        return {"ok": True, "expression": expr, "result": int(v) if float(v).is_integer() else v}
    except Exception as e:
        return {"ok": False, "error": str(e), "expression": expression}


def current_date(offset_days: int = 0, **_) -> dict:
    today = dt.date.today()
    target = today + dt.timedelta(days=int(offset_days or 0))
    return {"ok": True, "today": today.isoformat(), "weekday": today.strftime("%A"),
            "offset_days": int(offset_days or 0), "target_date": target.isoformat(),
            "target_weekday": target.strftime("%A")}


def weather(location: str, **_) -> dict:
    """Open-Meteo (keyless). Fails soft when there is no network."""
    import requests
    try:
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": location, "count": 1}, timeout=8).json()
        if not g.get("results"):
            return {"ok": False, "error": f"unknown location {location}"}
        r0 = g["results"][0]
        f = requests.get("https://api.open-meteo.com/v1/forecast", timeout=8, params={
            "latitude": r0["latitude"], "longitude": r0["longitude"], "current_weather": True,
            "daily": "temperature_2m_max,temperature_2m_min,windspeed_10m_max", "forecast_days": 3}).json()
        return {"ok": True, "location": f"{r0['name']}, {r0.get('country', '')}",
                "current": f.get("current_weather"), "daily": f.get("daily")}
    except Exception as e:
        return {"ok": False, "error": f"weather service unreachable: {type(e).__name__}"}


def csv_lookup(query: str, file: str, base_dir: str = ".", column: str | None = None, limit: int = 5, **_) -> dict:
    p = Path(base_dir) / file
    try:
        rows = list(csv.DictReader(open(p, newline="", encoding="utf8")))
    except Exception as e:
        return {"ok": False, "error": f"cannot read {file}: {e}"}
    if not rows:
        return {"ok": True, "rows": [], "file": file}
    q = normalize_text(query)
    qt = set(tokens(query))
    # exact matches only count on identifying columns (all values unique, e.g. part_no, description);
    # a supplier or maker name appears in many rows and must not select an arbitrary one
    ident = [c for c in rows[0] if len({r[c] for r in rows}) == len(rows)]
    scored = []
    for r in rows:
        vals = [r[c] for c in ([column] if column and column in r else ident)]
        exact = any(v and normalize_text(v) and (normalize_text(v) == q or
                    (len(normalize_text(v)) >= 4 and re.search(r"(?<![a-z0-9])" + re.escape(normalize_text(v)) + r"(?![a-z0-9])", q)))
                    for v in vals)
        rt = set(tokens(" ".join(r.values())))
        ov = len(qt & rt) / max(1, len(qt))
        score = 2.0 + ov if exact else ov
        if score >= 0.5:
            scored.append((score, r))
    scored.sort(key=lambda x: -x[0])
    return {"ok": True, "file": file, "rows": [r for _, r in scored[:limit]],
            "match": "exact" if scored and scored[0][0] >= 2 else ("fuzzy" if scored else "none")}


REGISTRY: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        "csv_lookup", "Look up rows in a structured CSV table by identifier or name (exact values such as part "
        "numbers, prices, stock levels, lead times).",
        {"query": "string", "column": "optional string"},
        ["catalogue", "catalog", "part number", "part no", "price", "stock", "inventory", "sku", "spares",
         "spare part", "look up", "lookup", "availability", "lead time", "supplier", "item code", "table",
         "spreadsheet", "price list", "rate card"],
        needs_csv=True, fn=csv_lookup),
    "calculator": ToolSpec(
        "calculator", "Evaluate an arithmetic expression exactly (totals, quantities x unit price, discounts, "
        "pro-rata amounts).", {"expression": "string"},
        ["calculate", "calculation", "total", "totals", "cost of", "how much would", "quote", "quotation",
         "sum", "multiply", "discount", "pro-rata", "pro rata", "estimate the cost", "budget", "compute",
         "order value", "add up"], fn=calculator),
    "weather": ToolSpec(
        "weather", "Current weather and 3-day forecast for a named place (Open-Meteo, keyless).",
        {"location": "string"},
        ["weather", "forecast", "wind", "temperature", "rain", "storm", "sea state", "climate today"], fn=weather),
    "current_date": ToolSpec(
        "current_date", "Today's date, optionally offset by N days (for deadlines, lead times, expiry).",
        {"offset_days": "integer"},
        ["today", "current date", "deadline", "lead time", "delivery date", "arrive by", "when will",
         "expiry", "expire", "due date", "days from now", "how long until", "by when"], fn=current_date),
}


def select_tools(brief: str, requirements: dict, docs, llm_vote: list[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Deterministic evidence gate. Returns (attached, rejected) with reasons.

    Signals are searched in the *brief and requester clarifications only*, never in the
    documents: an HR handbook that mentions a date must not earn a date tool.
    """
    req_text = " ".join([brief, requirements.get("scope", ""),
                         " ".join(c.get("a", "") for c in requirements.get("clarifications", [])),
                         " ".join(t.get("topic", "") for t in requirements.get("tool_topics", []))])
    nt = " " + normalize_text(req_text) + " "
    csvs = [d.id for d in docs if d.table]
    attached, rejected = [], []
    for name, spec in REGISTRY.items():
        hits = [s for s in spec.brief_signals if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", nt)]
        reason_bits = []
        ok = bool(hits)
        if spec.needs_csv:
            if not csvs:
                ok = False
                reason_bits.append("no CSV/table in the document folder")
        if ok:
            cfg = {"file": csvs[0]} if spec.needs_csv else {}
            if spec.needs_csv and len(csvs) > 1:
                cfg = {"file": csvs[0], "other_files": csvs[1:]}
            attached.append({"name": name, "config": cfg,
                             "reason": f"brief/requirements signal: {', '.join(hits[:4])}" +
                                       (f"; table data: {', '.join(csvs)}" if spec.needs_csv else ""),
                             "llm_vote": (name in llm_vote) if llm_vote is not None else None})
        else:
            if not hits:
                reason_bits.insert(0, "no brief/requirements signal for this capability")
            rejected.append({"name": name, "reason": "; ".join(reason_bits),
                             "llm_vote": (name in llm_vote) if llm_vote is not None else None})
    return attached, rejected


def run_tool(name: str, args: dict, config: dict, base_dir: str) -> dict:
    spec = REGISTRY.get(name)
    if not spec:
        return {"ok": False, "error": f"unknown tool {name}"}
    kw = dict(config or {})
    kw.update(args or {})
    if spec.needs_csv:
        kw["base_dir"] = base_dir
    try:
        return spec.fn(**kw)
    except TypeError as e:
        return {"ok": False, "error": f"bad arguments: {e}"}
