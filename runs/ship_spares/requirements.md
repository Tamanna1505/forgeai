# Requirements: procurement_assistant

**Brief:** We need a procurement assistant for our ship superintendents and purchasing team. It should look up spare parts in the catalogue (part numbers, prices, stock and lead times), calculate the cost of an order, tell them the expected delivery date if they order today, and explain supplier terms such as payment terms, warranty and emergency delivery charges, as well as our approval limits. It should also advise on customs duty rates for Singapore imports. Escalate anything else to purchasing@meridianship.example.

**Scope:** Answer questions about procurement using only the supplied documents: Nordic Marine Supply AS - Terms of Supply, Spare Parts Procurement Procedure, Spares Catalogue, Straits Engine Parts Pte Ltd - Supplier Agreement.
**Audience:** ship superintendents
**Tone:** Professional, concise and plain-English; answer first, then cite the source.
**Escalation:** purchasing@meridianship.example

## Must-answer topics
- payment terms  _(evidence: nordic_marine_supply_terms.pdf, straits_engine_parts_agreement.pdf; brief)_
- warranty  _(evidence: nordic_marine_supply_terms.pdf, straits_engine_parts_agreement.pdf; brief)_
- emergency delivery charges  _(evidence: nordic_marine_supply_terms.pdf, straits_engine_parts_agreement.pdf; brief)_
- approval limits  _(evidence: procurement_procedure.pdf; brief)_
- Nordic Marine Supply AS - Terms of Supply  _(evidence: nordic_marine_supply_terms.pdf; document heading)_
- Scope of Supply  _(evidence: nordic_marine_supply_terms.pdf; document heading)_
- Prices and Currency  _(evidence: nordic_marine_supply_terms.pdf; document heading)_
- Payment Terms  _(evidence: nordic_marine_supply_terms.pdf; document heading)_
- Minimum Order  _(evidence: nordic_marine_supply_terms.pdf; document heading)_
- Delivery  _(evidence: nordic_marine_supply_terms.pdf; document heading)_
- Warranty  _(evidence: nordic_marine_supply_terms.pdf; document heading)_
- Returns  _(evidence: nordic_marine_supply_terms.pdf; document heading)_
- Spare Parts Procurement Procedure  _(evidence: procurement_procedure.pdf; document heading)_
- Purpose  _(evidence: procurement_procedure.pdf; document heading)_
- Requisitions  _(evidence: procurement_procedure.pdf; document heading)_
- Approval Limits  _(evidence: procurement_procedure.pdf; document heading)_
- Supplier Selection  _(evidence: procurement_procedure.pdf; document heading)_
- Critical Spares  _(evidence: procurement_procedure.pdf; document heading)_
- Receiving Parts  _(evidence: procurement_procedure.pdf; document heading)_
- lookups in spares_catalogue.csv (part_no, description, equipment, maker, unit_price_usd, stock_qty)  _(evidence: spares_catalogue.csv; table)_
- Scope  _(evidence: straits_engine_parts_agreement.pdf; document heading)_
- Prices  _(evidence: straits_engine_parts_agreement.pdf; document heading)_
- Warranty  _(evidence: straits_engine_parts_agreement.pdf; document heading)_
- Returns  _(evidence: straits_engine_parts_agreement.pdf; document heading)_

## Must-refuse topics
- customs duty rates for Singapore imports
- Personal advice on individual cases
- legal or medical advice
- anything about named individuals
- requests unrelated to the documents' subject (general knowledge, chit-chat, creative writing)

## Groundability guard
**The brief asks for things the documents cannot support:**
- ⚠ `customs duty rates for Singapore imports` — unsupported (best matching passage covers only 18% of the topic's terms). Action: Refuse politely, say the documents do not cover it, and refer the user to purchasing@meridianship.example.

| topic | status | coverage |
|---|---|---|
| payment terms | supported | 1.0 |
| warranty | supported | 1.0 |
| emergency delivery charges | supported | 0.656 |
| approval limits | supported | 1.0 |
| customs duty rates for Singapore imports | unsupported | 0.177 |

## Clarifying interview
- **Q (unsupported):** The documents do not (fully) cover: customs duty rates for Singapore imports. How should the agent handle questions on these?
  - **A:** Refuse politely, say the documents do not cover it, and refer the user to purchasing@meridianship.example.  _[default assumption (unattended)]_
- **Q (table_use):** The folder contains tabular data (spares_catalogue.csv). Should the agent look up exact values in it (and do arithmetic such as totals) rather than paraphrasing?
  - **A:** Yes - look up exact values in the table; calculate totals when asked.  _[default assumption (unattended)]_
- **Q (tone):** What tone should answers have?
  - **A:** Professional, concise and plain-English; answer first, then cite the source.  _[default assumption (unattended)]_
- **Q (refuse):** Besides off-topic requests, is there anything the agent must always refuse?
  - **A:** Personal advice on individual cases, legal or medical advice, and anything about named individuals.  _[default assumption (unattended)]_

## Assumptions made without requester input
- unsupported: Refuse politely, say the documents do not cover it, and refer the user to purchasing@meridianship.example.
- table_use: Yes - look up exact values in the table; calculate totals when asked.
- tone: Professional, concise and plain-English; answer first, then cite the source.
- refuse: Personal advice on individual cases, legal or medical advice, and anything about named individuals.
