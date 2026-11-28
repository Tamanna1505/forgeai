# Requirements: hr_policy_assistant

**Brief:** I need an assistant that answers HR policy questions for shore staff at Meridian Shipping - things like annual leave, sick leave, parental leave, travel expense claims and the grievance process, and also payroll tax deductions. It should be friendly but concise and must not give legal advice.

**Scope:** Answer questions about HR policy using only the supplied documents: Grievance and Conduct Policy, Leave and Absence Policy, Travel and Expenses Policy.
**Audience:** shore staff
**Tone:** Friendly but concise. Avoid jargon and keep explanations clear and straightforward.
**Escalation:** The HR department or payroll team that owns these documents (e.g. the relevant department).

## Must-answer topics
- annual leave  _(evidence: leave_and_absence_policy.pdf; brief)_
- sick leave  _(evidence: leave_and_absence_policy.pdf; brief)_
- parental leave  _(evidence: leave_and_absence_policy.pdf; brief)_
- travel expense claims  _(evidence: travel_and_expenses_policy.pdf; brief)_
- grievance process  _(evidence: grievance_and_conduct_policy.pdf; brief)_
- Grievance and Conduct Policy  _(evidence: grievance_and_conduct_policy.pdf; document heading)_
- Standards of Conduct  _(evidence: grievance_and_conduct_policy.pdf; document heading)_
- Raising a Grievance Informally  _(evidence: grievance_and_conduct_policy.pdf; document heading)_
- Formal Grievance Procedure  _(evidence: grievance_and_conduct_policy.pdf; document heading)_
- Appeals  _(evidence: grievance_and_conduct_policy.pdf; document heading)_
- Whistleblowing  _(evidence: grievance_and_conduct_policy.pdf; document heading)_
- Disciplinary Process  _(evidence: grievance_and_conduct_policy.pdf; document heading)_
- Leave and Absence Policy  _(evidence: leave_and_absence_policy.pdf; document heading)_
- Purpose and Scope  _(evidence: leave_and_absence_policy.pdf; document heading)_
- Annual Leave  _(evidence: leave_and_absence_policy.pdf; document heading)_
- Carry-Over and Encashment  _(evidence: leave_and_absence_policy.pdf; document heading)_
- Sick Leave  _(evidence: leave_and_absence_policy.pdf; document heading)_
- Parental Leave  _(evidence: leave_and_absence_policy.pdf; document heading)_
- Compassionate and Special Leave  _(evidence: leave_and_absence_policy.pdf; document heading)_
- Unpaid Leave and Sabbaticals  _(evidence: leave_and_absence_policy.pdf; document heading)_
- Travel and Expenses Policy  _(evidence: travel_and_expenses_policy.pdf; document heading)_
- Principles  _(evidence: travel_and_expenses_policy.pdf; document heading)_
- Approval  _(evidence: travel_and_expenses_policy.pdf; document heading)_
- Air Travel  _(evidence: travel_and_expenses_policy.pdf; document heading)_

## Must-refuse topics
- legal advice
- payroll tax deductions
- Personal advice on individual cases
- legal or medical advice
- anything about named individuals
- requests unrelated to the documents' subject (general knowledge, chit-chat, creative writing)

## Groundability guard
**The brief asks for things the documents cannot support:**
- ⚠ `payroll tax deductions` — unsupported (best matching passage covers only 33% of the topic's terms). Action: Refuse politely, say the documents do not cover it, and refer the user to the responsible team.

| topic | status | coverage |
|---|---|---|
| annual leave | supported | 1.0 |
| sick leave | supported | 1.0 |
| parental leave | supported | 1.0 |
| travel expense claims | supported | 1.0 |
| grievance process | supported | 1.0 |
| payroll tax deductions | unsupported | 0.333 |

## Clarifying interview
- **Q (unsupported):** The documents do not (fully) cover: payroll tax deductions. How should the agent handle questions on these?
  - **A:** Refuse politely, say the documents do not cover it, and refer the user to the responsible team.  _[default assumption (unattended)]_
- **Q (escalation):** When the agent cannot answer, who should it refer people to?
  - **A:** The HR department or payroll team that owns these documents (e.g. the relevant department).  _[default assumption (unattended)]_
- **Q (refuse):** Besides off-topic requests, is there anything the agent must always refuse?
  - **A:** Personal advice on individual cases, legal or medical advice, and anything about named individuals.  _[default assumption (unattended)]_
- **Q (tone):** How should the assistant's tone be for this audience (HR staff at Meridian Shipping)?
  - **A:** Friendly but concise. Avoid jargon and keep explanations clear and straightforward.  _[default assumption (unattended)]_
- **Q (table_use):** For tabular data, should the assistant provide exact lookups or perform arithmetic operations based on the data?
  - **A:** Provide exact lookups for specific information in tables. Do not perform arithmetic operations unless explicitly requested to do so.  _[default assumption (unattended)]_

## Assumptions made without requester input
- unsupported: Refuse politely, say the documents do not cover it, and refer the user to the responsible team.
- escalation: The HR department or payroll team that owns these documents (e.g. the relevant department).
- refuse: Personal advice on individual cases, legal or medical advice, and anything about named individuals.
- tone: Friendly but concise. Avoid jargon and keep explanations clear and straightforward.
- table_use: Provide exact lookups for specific information in tables. Do not perform arithmetic operations unless explicitly requested to do so.
