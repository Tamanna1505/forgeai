"""Builds the demo document folders from the LLM-synthesised sources.

  demos/<demo>/source_md/*.md  --(reportlab)-->  demos/<demo>/docs/*.pdf
  ship_spares catalogue.csv is generated from a seeded parts list below.

The markdown sources were written by an LLM from the prompts in
demos/SYNTHESIS_PROMPTS.md; this script only renders them.
"""
import csv
import random
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).parent


def render_pdf(md: Path, pdf: Path):
    ss = getSampleStyleSheet()
    lines = [l for l in md.read_text().splitlines()]
    story = [Paragraph(lines[0], ss["Title"]), Paragraph(lines[1], ss["Italic"]), Spacer(1, 12)]
    for l in lines[2:]:
        if not l.strip():
            continue
        if l[:2].strip().rstrip(".").isdigit() and len(l) < 60:
            story += [Spacer(1, 6), Paragraph(l, ss["Heading2"])]
        else:
            story.append(Paragraph(l, ss["BodyText"]))
    SimpleDocTemplate(str(pdf), pagesize=A4, title=lines[0]).build(story)


PARTS = [  # description, equipment, maker, base price, supplier, critical
    ("Fuel injector nozzle", "Main engine", "MAN B&W", 412.50, "Nordic Marine Supply", "yes"),
    ("Fuel pump plunger and barrel", "Main engine", "MAN B&W", 2875.00, "Nordic Marine Supply", "yes"),
    ("Exhaust valve spindle", "Main engine", "MAN B&W", 6420.00, "Nordic Marine Supply", "yes"),
    ("Cylinder liner O-ring set", "Main engine", "MAN B&W", 186.40, "Nordic Marine Supply", "no"),
    ("Piston ring set", "Main engine", "MAN B&W", 3150.00, "Nordic Marine Supply", "yes"),
    ("Starting air valve", "Main engine", "MAN B&W", 1940.00, "Nordic Marine Supply", "yes"),
    ("Turbocharger bearing kit", "Turbocharger", "ABB", 5210.00, "Nordic Marine Supply", "yes"),
    ("Turbocharger air filter element", "Turbocharger", "ABB", 365.00, "Nordic Marine Supply", "no"),
    ("Main bearing shell", "Main engine", "MAN B&W", 2280.00, "Nordic Marine Supply", "no"),
    ("Cylinder head gasket", "Auxiliary engine", "Yanmar", 148.75, "Straits Engine Parts", "no"),
    ("Connecting rod bearing", "Auxiliary engine", "Yanmar", 322.00, "Straits Engine Parts", "no"),
    ("Fuel filter cartridge", "Auxiliary engine", "Yanmar", 46.20, "Straits Engine Parts", "no"),
    ("Lube oil filter element", "Auxiliary engine", "Yanmar", 58.90, "Straits Engine Parts", "no"),
    ("Thermostat valve", "Auxiliary engine", "Yanmar", 274.00, "Straits Engine Parts", "no"),
    ("Governor actuator", "Auxiliary engine", "Woodward", 4680.00, "Straits Engine Parts", "yes"),
    ("Purifier bowl seal ring", "Fuel oil purifier", "Alfa Laval", 92.30, "Nordic Marine Supply", "no"),
    ("Purifier gravity disc", "Fuel oil purifier", "Alfa Laval", 215.00, "Nordic Marine Supply", "no"),
    ("Purifier vertical shaft bearing", "Fuel oil purifier", "Alfa Laval", 768.00, "Nordic Marine Supply", "no"),
    ("Mechanical seal", "Cooling water pump", "Desmi", 534.00, "Straits Engine Parts", "no"),
    ("Pump impeller", "Cooling water pump", "Desmi", 1120.00, "Straits Engine Parts", "no"),
    ("Compressor valve plate", "Main air compressor", "Sperre", 845.00, "Nordic Marine Supply", "yes"),
    ("Compressor piston ring set", "Main air compressor", "Sperre", 312.00, "Nordic Marine Supply", "no"),
    ("Safety valve 30 bar", "Main air compressor", "Sperre", 498.00, "Nordic Marine Supply", "yes"),
    ("Circuit breaker 400A", "Main switchboard", "Terasaki", 3380.00, "Straits Engine Parts", "yes"),
    ("Contactor 3-pole", "Main switchboard", "Schneider", 265.00, "Straits Engine Parts", "no"),
    ("Insulation monitor relay", "Main switchboard", "Bender", 1460.00, "Straits Engine Parts", "no"),
    ("Hydraulic motor seal kit", "Mooring winch", "MacGregor", 690.00, "Nordic Marine Supply", "no"),
    ("Brake lining set", "Mooring winch", "MacGregor", 1275.00, "Nordic Marine Supply", "no"),
    ("Hydraulic hose assembly", "Deck crane", "MacGregor", 188.00, "Nordic Marine Supply", "no"),
    ("Slewing bearing seal", "Deck crane", "MacGregor", 2140.00, "Nordic Marine Supply", "no"),
    ("Steering gear pump", "Steering gear", "Rolls-Royce", 8950.00, "Nordic Marine Supply", "yes"),
    ("Steering gear relief valve", "Steering gear", "Rolls-Royce", 1185.00, "Nordic Marine Supply", "yes"),
    ("Boiler burner nozzle", "Auxiliary boiler", "Aalborg", 238.00, "Straits Engine Parts", "no"),
    ("Boiler water level gauge glass", "Auxiliary boiler", "Aalborg", 76.50, "Straits Engine Parts", "yes"),
    ("Oily water separator filter", "Oily water separator", "RWO", 412.00, "Straits Engine Parts", "yes"),
    ("UV lamp for ballast treatment", "Ballast water treatment", "Alfa Laval", 1630.00, "Nordic Marine Supply", "yes"),
]


def make_catalogue(path: Path, seed=7):
    rng = random.Random(seed)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part_no", "description", "equipment", "maker", "unit_price_usd", "stock_qty",
                    "lead_time_days", "supplier", "critical"])
        for i, (d, eq, mk, price, sup, crit) in enumerate(PARTS):
            pn = f"MS-{1001 + i * 7}"
            lead = rng.choice([7, 10, 14, 21, 28, 35, 42]) if sup.startswith("Nordic") else rng.choice([3, 5, 7, 10, 14])
            w.writerow([pn, d, eq, mk, f"{price:.2f}", rng.randint(0, 24), lead, sup, crit])


if __name__ == "__main__":
    for demo in ("hr_policy", "ship_spares"):
        out = ROOT / demo / "docs"
        out.mkdir(parents=True, exist_ok=True)
        for md in sorted((ROOT / demo / "source_md").glob("*.md")):
            render_pdf(md, out / (md.stem + ".pdf"))
    make_catalogue(ROOT / "ship_spares" / "docs" / "spares_catalogue.csv")
    # regression demo: HR documents v2 (leave policy revised; other documents unchanged)
    v2 = ROOT / "hr_policy" / "docs_v2"
    v2.mkdir(exist_ok=True)
    src = (ROOT / "hr_policy" / "source_md" / "leave_and_absence_policy.md").read_text()
    for a, b in [("Version 4.2, effective 1 January 2026", "Version 5.0, effective 1 January 2027"),
                 ("entitled to 25 working days", "entitled to 28 working days"),
                 ("up to 5 days of unused annual leave", "up to 3 days of unused annual leave"),
                 ("used by 31 March", "used by 28 February"),
                 ("up to 15 working days of certified sick leave", "up to 20 working days of certified sick leave")]:
        assert a in src, a
        src = src.replace(a, b)
    tmp = v2 / "_leave_v2.md"
    tmp.write_text(src)
    render_pdf(tmp, v2 / "leave_and_absence_policy.pdf")
    tmp.unlink()
    for p in (ROOT / "hr_policy" / "docs").glob("*.pdf"):
        if p.name != "leave_and_absence_policy.pdf":
            (v2 / p.name).write_bytes(p.read_bytes())
    print("demo document folders built")
