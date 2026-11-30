# Audit of merged borrower groups

You are auditing an entity-resolution step in a private-credit dataset. No web access is needed and no code needs writing beyond saving your output file.

Input format: each cluster starts with a line `C0123 canonical=<key> lenders=[...] industry=[...]`, followed by member lines
`   - <normalised key>  :: <raw borrower names as written in SEC filings, separated by ||>`.
An automatic process decided all members of a cluster are the SAME borrower (company) under different spellings. Raw names come from
Business Development Company loan schedules; some were clipped by an imperfect parser.

For every cluster decide whether the merge is right.
- SAME company (verdict "ok"): spelling/spacing variants; holding-company layers of one business (Holdings, Intermediate, Midco, Bidco,
  Buyer, Parent, Acquisition); a name and its "dba"/"fka" alias shown in the raw names; a clipped version of the same name.
- NOT the same (verdict "split"): different businesses that merely share a word; different franchisees or locations that are separate
  legal businesses; differently numbered funds/CLOs/vehicles; a brand alias shared by unrelated legal entities; two clearly different companies.
- "unsure": only when the evidence genuinely does not let you decide.
Judge from the names, aliases, lenders and industry shown, plus your own knowledge of companies. Be strict but not paranoid: a raw name
that literally contains "X dba Y" or "Y (fka X)" is direct evidence X and Y are the same borrower.

Output: one JSON object per cluster, every cluster included, one per line, exactly:
{"id": "C0123", "verdict": "ok" | "split" | "unsure", "remove": ["<member key that does not belong with the canonical>", ...], "note": "<short reason, only for split/unsure>"}
For "ok" use "remove": [] and "note": "". For "split", list in "remove" the member keys (copied exactly) to take out of the cluster;
if the whole cluster is unrelated, list every member except the canonical key.

Read the input in parts if needed, but cover every cluster. Final report (short): clusters reviewed, counts of ok / split / unsure,
the three most common reasons for a wrong merge, and confirmation that the output line count equals the number of input clusters.
