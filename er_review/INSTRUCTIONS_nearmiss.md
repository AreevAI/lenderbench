# Audit of missed borrower merges

You are auditing an entity-resolution step in a private-credit dataset for MISSED merges. No web access is needed and no code needs
writing beyond saving your output file.

Input format: each pair is three lines:
P0123
   A: <normalised key> :: <raw borrower names as written in SEC filings, separated by ||> :: lenders=[...] industry=[...]
   B: <normalised key> :: <raw names> :: lenders=[...] industry=[...]
These are pairs of borrower keys that look similar but that an automatic process did NOT merge. Raw names come from Business
Development Company loan schedules; some were clipped by an imperfect parser (e.g. a leading word dropped).

For every pair decide whether A and B are the SAME borrower (company):
- "same": spelling/spacing variants; holding-company layers of one business (Holdings, Intermediate, Midco, Bidco, Buyer, Parent,
  Acquisition); one is a clipped or extended version of the other and the lenders/industry are consistent; a known rename.
- "different": different businesses sharing a word; different franchisees/locations; differently numbered funds, CLOs or vehicles;
  different subsidiaries with distinct businesses.
- "unsure": only when the evidence genuinely does not allow a decision.
Use the names, lenders and industry shown plus your own knowledge of companies. Shared lenders and matching industry support "same";
do not merge on one generic shared word.

Output: one JSON object per pair, every pair included, one per line, exactly:
{"id": "P0123", "verdict": "same" | "different" | "unsure", "a": "<key A copied exactly>", "b": "<key B copied exactly>", "note": "<short reason>"}

Final report (short): pairs reviewed, counts of same / different / unsure, the most common patterns among the "same" pairs (so a rule
could catch them), and confirmation that the output line count equals the number of input pairs.
