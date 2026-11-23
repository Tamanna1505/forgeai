# How the demo documents were made

All demo documents are **synthetic**. The text in `*/source_md/*.md` was written by an LLM (Claude, in the
build session) from the prompts below; `demos/synthesize.py` renders them to PDF with reportlab and generates
the spares catalogue CSV from a seeded parts list. Re-create everything with `python demos/synthesize.py`.

The documents were written *before* any factory heuristics were tuned, and the factory was then also checked
against a third corpus it was never developed on (`tests/fixtures/it_helpdesk`, Markdown + plain text).

## HR policy assistant (demo 1)

> Write three short internal HR policy documents for "Meridian Shipping Ltd", a ship-management company, for
> its shore-based (office) staff: (1) a Leave and Absence Policy, (2) a Travel and Expenses Policy, (3) a
> Grievance and Conduct Policy. Each should have a title line, a version/effective-date line, and 6-8 numbered
> sections. Use concrete, checkable rules: day counts, notice periods, money limits in USD, approvers by role,
> deadlines. Keep each section to 2-6 plain sentences. Do not mention payroll tax or salary deductions anywhere
> (we will test whether the factory notices that gap). Make some rules appear in two documents in related form
> (e.g. line-manager approval) so cross-document questions are possible.

Then, for the regression demo:

> Produce version 5.0 of the Leave and Absence Policy that changes exactly these rules: annual leave 25 -> 28
> working days, carry-over 5 -> 3 days, carry-over deadline 31 March -> 28 February, full-pay sick leave
> 15 -> 20 working days. Keep everything else identical.

(Implemented as deterministic string replacements in `synthesize.py` so the diff is exact.)

## Ship-spares procurement assistant (demo 2)

> Write two supplier framework agreements for spare parts for a ship manager, Meridian Shipping Ltd:
> "Nordic Marine Supply AS" (European warehouses) and "Straits Engine Parts Pte Ltd" (Singapore). Cover scope,
> prices/discount thresholds, payment terms, minimum order, delivery/emergency surcharges, warranty and returns,
> with different numbers per supplier so the two can be confused. Then write an internal "Spare Parts
> Procurement Procedure" with requisition rules, approval limits by order value, supplier selection, critical
> spares and receiving. Numbered sections, short plain sentences, concrete numbers. Do not mention customs or
> import duty anywhere.

> List about 35 realistic marine spare parts (description, equipment, maker, plausible USD unit price,
> supplier = one of the two suppliers above, critical yes/no).

Part numbers, stock quantities and lead times were generated with `random.Random(7)` in `synthesize.py`.

## Briefs

The two briefs (`*/brief.txt`) were written by hand to stress specific factory behaviours:
- HR: asks for one topic the documents do not cover (payroll tax deductions) and gives a must-refuse topic.
- Procurement: needs 3 of the 4 tools (lookup, calculator, current date — never weather) and asks for one
  unsupported topic (customs duty rates).
