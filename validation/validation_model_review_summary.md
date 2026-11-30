# Validation sheets: model pre-review summary

**This is a model review.** A language model read every row of both samples and recorded a verdict. Nothing was looked up in the filings or on the web. The rates below are the model's estimates and should not be quoted as validated error rates.

Files produced (same folder):

- `borrower_groups_model_review.csv` (150 rows)
- `filing_lines_model_review.csv` (373 rows)

## 1. Borrower-merge sheet (`borrower_groups_model_review.csv`, 150 merged groups)

| Model verdict | Count | Rate |
|---|---|---|
| y (same company) | 130 | 86.7% |
| n (false merge) | 6 | 4.0% |
| unsure | 14 | 9.3% |

Confidence: 96 high, 41 medium, 13 low. Of the 130 "y" verdicts, 94 are high confidence and 36 medium.

Rows flagged for attention (every n, unsure, or low/medium confidence): **56 of 150**. The other 94 are high-confidence "y" (plural, punctuation, legal suffix, industry-label prefix, typo).

If every "unsure" turned out to be a false merge, the false-merge rate would be 20 of 150 (13.3%); if none did, 6 of 150 (4.0%).

### False merges found (n)

| Row | What was merged |
|---|---|
| 10 | Filer name "Audax Private Credit Fund" merged with borrower Certified Collision |
| 125 | Filer name "Audax Credit BDC" merged with borrower Dynatect |
| 30 | "paint" / Wesco Group (auto paint distributor) merged with Wesco Aircraft |
| 49 | McAfee (consumer) merged with McAfee Enterprise |
| 56 | MHE / OnPoint Group merged with OnPoint Industrial Services |
| 24 | LSB Industries merged with LSL Industries (could be a typo; medium confidence) |

### Recurring patterns

- **Generic one-word remainder** after the pipeline stripped words, which could match unrelated companies: rows 5 (orthopaedic), 52 (mechanical), 86 (media), 105 (parts), 124 (summit). Also the bare variants in 3 (bolt), 23 (allstar / athlete), 50 (cogen), 107 (pavement).
- **Filer or fund name leaking into the borrower name** (Audax filings): rows 10, 125. Both produce a false merge.
- **Industry label stuck to the front of the name** (machinery, insurance, media, health care technology): rows 7, 14, 18, 39, 41, 64, 99, 116, 134. These merges are correct, but they show the same parsing fault seen in the filing-line sheet.
- **Legal-entity name merged with trade name (dba)**: mostly correct where I know the pair (rows 4, 21, 46, 82, 83, 109, 140) but depends on outside knowledge; the ones I could not confirm are rows 11, 32, 53, 66, 80, 110, 112, 144.
- **Group label does not match the names**: row 12 (group "mica tool", names are Accel Compression).

### Look at first

1. The six n rows: 10, 125, 30, 49, 56, 24.
2. The 14 unsure rows: 2, 3, 5, 25, 36, 52, 53, 86, 93, 95, 105, 112, 124, 137.
3. Medium-confidence dba pairs: 11, 32, 66, 80, 110, 144, and the receivables vehicle in row 91.

## 2. Filing-line sheet (`filing_lines_model_review.csv`, 373 lines)

### How the verdicts were assigned

- "na" is used whenever the filing line does not show the information. **This includes cases where the parsed field is populated** (the value came from somewhere other than the line text and cannot be checked in this sheet). Those rows carry "Populated but not shown in the filing line" in `model_note`. This applies to 221 spreads, 28 maturities and 6 pik=True flags. This is a looser use of "na" than the sheet instructions, chosen so that the attention flag stays useful; the human may prefer to treat these as "unsure".
- "Senior Secured" and "Senior Secured Loans" parsed as first_lien, "One stop" as unitranche, "Junior Secured" as second_lien, and an unqualified loan parsed as term_loan were all accepted as "y".
- borrower_correct is "n" if either the parsed name is wrong (truncated, misspelled, or carrying extra words) or the resolved borrower looks like a different company.
- pik=False was judged "y" only when the line shows the rate terms and no PIK; otherwise "na".
- lender_group was judged once per filer from general knowledge of BDC managers.

### Counts and error rates (error rate = n / (y + n))

| Field | y | n | na | unsure | Error rate | Judgeable rows |
|---|---|---|---|---|---|---|
| borrower_correct | 358 | 14 | 0 | 1 | 3.8% | 372 |
| lender_group_correct | 276 | 89 | 0 | 8 | 24.4% | 365 |
| seniority_correct | 280 | 0 | 83 | 10 | 0.0% | 280 |
| facility_correct | 318 | 0 | 53 | 2 | 0.0% | 318 |
| spread_correct | 109 | 5 | 258 | 1 | 4.4% | 114 |
| maturity_correct | 128 | 6 | 239 | 0 | 4.5% | 134 |
| pik_correct | 115 | 7 | 251 | 0 | 5.7% | 122 |

borrower_name_truncated: 3 y (rows 2, 51, 56), 370 n, so 0.8% of lines.

Only about a third of lines show a spread, maturity or rate terms, so those three error rates rest on 114 to 134 rows each. No 2021 line shows a spread or rate terms, so spread and PIK are unjudged for that year.

Rows flagged for attention: **139 of 373**. Of these, 93 are flagged only because of the lender group (60 of them Owl Rock, see below). **46 rows** have a parsing or borrower issue: 32 with at least one "n" and 14 with only "unsure".

### By stratum, where it differs

| Field | Large-lender (186) | Small-lender (187) |
|---|---|---|
| lender_group n | 2 | 87 |
| borrower n | 4 | 10 |
| maturity n / judgeable | 6 / 56 (10.7%) | 0 / 78 |
| pik n / judgeable | 2 / 53 | 5 / 69 |
| spread n / judgeable | 2 / 52 | 3 / 62 |
| seniority unsure | 9 | 1 |
| flagged rows | 27 | 112 |

By year, lender_group "n" falls from 31 of 62 in 2021 to 3 of 62 in 2026 (the Owl Rock names disappear after the rename). PIK errors cluster in 2023 (4 of 7). Other fields show no clear year pattern at this sample size.

### Recurring error patterns

1. **Lender groups not merged across fund names of one manager** (89 rows, likely systematic).
   - Owl Rock Capital Corp, II, III, Core Income, Technology Finance, Technology Finance II each form their own group instead of joining "Blue Owl": 60 rows, e.g. 8, 27, 31, 36, 45.
   - Venture Lending & Leasing VIII / IX and WTI Fund X / XI (one manager) in four groups: e.g. 49, 58, 95, 163, 209.
   - FS Energy & Power Fund and FS Specialty Lending Fund (same fund, renamed) in two groups: e.g. 24, 59, 107, 169.
   - Portman Ridge has its own group while Logan Ridge is in "BC Partners": e.g. 70, 123, 130, 215.
   - AMG Comvest and John Hancock Comvest in separate groups: 131, 149, 270, 322, 336.
   - Side effect: Owl Rock Capital Corp lines sit in the "small-lender" stratum, which suggests the large/small split was computed on the fragmented groups.
2. **PIK flag set to True when the line shows no PIK** (7 rows). Five are Fidus lines that print "Rate PIK 0.00%" (78, 97, 105, 138, 275); two are StepStone lines whose column header contains "PIK Rate" (109, 332). The flag appears to be triggered by the word "PIK" rather than a non-zero PIK rate.
3. **Maturity stated in the line but left blank** (5 rows). CION lines in the form "7/16/2023 Maturity" (6, 47, 48, 303) and a Crescent month/year date "09/2025" (151; the same format was parsed in row 339). One wrong date: row 235 (line 9/15/2031, parsed 2031-09-05).
4. **Spread stated but missed or wrong** (5 rows). Blank despite a stated spread: 194 ("2.00% Cash + 4.50% PIK"), 218 ("SOFR + 2.750%"), 359 ("Spread 5.75%"). Wrong value: 267 (line 9.10%, parsed 900), 301 (line 8.26% plus 3.25% PIK, parsed 1059).
5. **Parsed borrower carries extra words or loses words** (10 rows).
   - Industry label in front: 162 ("Capital Goods ..."), 244 ("Cannabis ...").
   - Column label "Investment" attached: 56, 188, 356.
   - Facility text attached: 306 ("| One stop 2"), 311 ("(Delayed Draw) (Netherlands)").
   - Lost leading words: 2, 51, 56. Dropped letter: 135 (Aramsco parsed as Aramco).
6. **Resolved borrower looks like a different company** (4 rows): 32 (FCM Industries Holdco to AFC Industries), 209 (BW Industries to Helix Acquisition Holdings / MW Industries), 266 (FR Refuel to 4Refuel), 284 (Atlas Purchaser to Atlas US Finco). Row 71 has the right company but the resolved name carries an industry label.
7. **Seniority inferred from weak wording** (10 unsure rows). "Secured Debt" parsed as first_lien on Main Street lines (86, 88, 148, 174, 191, 302) and "Secured Loan" in 320; "Senior loan(s)" left as unknown in 198, 335, 354.

### Look at first

1. One decision on the lender-group question (Owl Rock / Blue Owl, WTI, FS, Portman Ridge, Comvest). It settles 89 rows at once.
2. The 32 rows with a field-level "n": 2, 6, 32, 47, 48, 51, 56, 78, 97, 105, 109, 135, 138, 151, 162, 188, 194, 209, 218, 235, 244, 266, 267, 275, 284, 301, 303, 306, 311, 332, 356, 359.
3. The 14 rows with only "unsure": 71, 86, 88, 148, 174, 191, 198, 269, 293, 302, 320, 335, 345, 354.
4. The 8 lender-group "unsure" rows where I do not know the manager: 69, 71, 106, 177, 206, 222, 335, 367.
5. A sample of the 234 unflagged rows, to check that the model's "y" verdicts hold.

## 3. Where the model's judgments are weakest

- **Anything that needs knowledge outside the sheet.** Borrower-merge verdicts on dba / holdco pairs, the four "resolved borrower is a different company" calls (32, 209, 266, 284), and all lender-group verdicts come from the model's memory of company and manager names, which can be wrong or out of date. The lender-group "n" for the Comvest funds and the "unsure" for Manulife are the least certain.
- **Spread, maturity and PIK for most rows are not judged at all.** 221 populated spreads, 28 populated maturities and 6 pik=True flags do not appear in the line text, so the error rates for these fields cover only the lines that print the terms. Lines that print terms come from different filers than lines that do not, so the rates may not carry over.
- **Seniority and facility show zero "n" partly by convention.** "Senior Secured" as first_lien and unqualified loans as term_loan were accepted. A stricter reviewer would move some "y" to "n" or "unsure", notably the Main Street "Secured Debt" rows.
- **Stepstone revolver spreads of 50 bps** (108, 332) match the line but are probably unfunded commitment fees, not loan spreads; marked "y" because the line supports them.
- **Cut-off lines.** Where the line is truncated before the rate or date (1, 15, 89, 133, 146, 179, 186, 231, 305, 316, 366) the field was marked "na".
- **Small counts.** Each error rate for spread, maturity and PIK rests on 5 to 7 errors; a few changed verdicts would move the rate by several points.
