# LenderBench second-pass data-quality review

**This is a model review.** Every verdict below was made by a language model from its own recall of BDC managers and borrowers, with no web lookup and no access to the filings beyond the lines in the sample files. Treat "medium" and "low" items as leads to verify, not facts.

Output files (all in `research/docs/`):

| File | Rows | Content |
|---|---|---|
| `lender_groups_review.csv` | 205 | every filer row with current and proposed lender group |
| `borrower_groups_second_review.csv` | 56 | second verdict on the flagged borrower merges |
| `filing_lines_second_review.csv` | 46 | second verdict on the flagged filing-line fields |

## Counts

| Task | Reviewed | Result | Agreement with first review |
|---|---|---|---|
| 1. Lender groups | 205 filer rows (109 current groups) | 26 rows change group: 23 high, 2 medium, 1 low. 109 groups become 90 | all five first-review findings confirmed; six more added |
| 2. Borrower merges | 56 flagged clusters | 36 keep merged, 10 split, 10 unsure | 50 of 56 (89%) |
| 3. Filing lines | 46 flagged rows, one field each | 37 wrong, 7 unsure, 2 acceptable | 39 of 46 (85%) |

The 93 filing-line rows flagged only for lender group were not re-judged in task 3; task 1 covers them.

## Task 1: proposed lender-group changes

Rule used: one group per adviser platform that originates the loans. A CIK always stays in one group.

| Old group | Filer (CIK) | New group | Confidence | Why |
|---|---|---|---|---|
| Owl Rock Capital Corp | 1655888 | Blue Owl | high | rename, same CIK |
| Owl Rock Capital Corp Ii | 1655887 | Blue Owl | high | rename, same CIK |
| Owl Rock Capital Corp Iii | 1807427 | Blue Owl | high | rename, same CIK |
| Owl Rock Core Income Corp. | 1812554 | Blue Owl | high | renamed Blue Owl Credit Income Corp, same CIK |
| Owl Rock Technology Finance Corp. | 1747777 | Blue Owl | high | rename, same CIK |
| Owl Rock Technology Finance Corp. Ii | 1889668 | Blue Owl | high | rename, same CIK |
| Portman Ridge Finance Corp | 1372807 | BC Partners | high | renamed BCP Investment Corp, same CIK |
| Fs Energy & Power Fund | 1501729 | FS Specialty Lending | high | rename, same CIK; not merged into FS KKR (adviser is FS alone) |
| Fs Specialty Lending Fund | 1501729 | FS Specialty Lending | high | same fund |
| Amg Comvest Senior Lending Fund | 1987221 | Comvest | high | rename, same CIK |
| John Hancock Comvest Private Income Fund | 1987221 | Comvest | high | same fund |
| Commonwealth Credit Partners Bdc I, Inc. | 1841514 | Comvest | medium | adviser recalled as a Comvest affiliate; verify |
| Silver Capital Holdings Llc | 1674760 | Goldman Sachs | high | same CIK as Goldman Sachs Private Middle Market Credit LLC |
| Onex Falcon Direct Lending Bdc Fund | 1860424 | Onex | high | rename, same CIK |
| Onex Direct Lending Bdc Fund | 1860424 | Onex | high | same fund |
| Venture Lending & Leasing Viii, Inc. | 1642862 | Western Technology Investment | high | same adviser (Westech / WTI) |
| Venture Lending & Leasing Ix, Inc. | 1717310 | Western Technology Investment | high | same adviser |
| Wti Fund X, Inc. | 1850938 | Western Technology Investment | high | same adviser |
| Wti Fund Xi, Inc. | 1987731 | Western Technology Investment | high | same adviser |
| Lord Abbett Private Credit Fund | 2008748 | Lord Abbett | high | sibling funds |
| Lord Abbett Private Credit Fund S | 2041841 | Lord Abbett | high | sibling funds |
| Muzinich Bdc, Inc. | 1779523 | Muzinich | high | sibling funds |
| Muzinich Corporate Lending Income Fund, Inc. | 1985375 | Muzinich | high | sibling funds |
| Jefferies Credit Partners Bdc Inc. | 1959604 | Jefferies Credit Partners | high | label change only |
| Senior Credit Investments, Llc | 1959568 | Jefferies Credit Partners | medium | recalled as a Jefferies-advised BDC; adjacent CIK; verify |
| Ccs Ix Portfolio Holdings, Llc | 2017636 | Crescent | low | "CCS IX" probably Crescent Credit Solutions IX; verify before applying |

Acquired advisers, deliberately **not** merged into the buyer because the original platform still originates the loans:

- HPS (bought by BlackRock, 2025) stays "HPS".
- Comvest (bought by Manulife / John Hancock, 2025) stays "Comvest"; Manulife Private Credit Fund stays its own group.
- Runway Growth (adviser bought by BC Partners, 2025) stays its own group.
- Twin Brook (Angelo Gordon, bought by TPG, 2023) stays "Twin Brook".
- OHA (owned by T. Rowe Price), Varagon (Man Group), WTI (P10), BlackRock TCP: no change needed.

Unsure, left unchanged: **APS BDC, LLC** (CIK 2083477), manager not known to me.

### Existing substring rules

- No current multi-filer group merges unrelated filers. I checked every member of every group; the non-obvious ones are right (Phillip Street and West Bay under Goldman Sachs; LGAM, T Series, SL Investment and North Haven under Morgan Stanley; Hancock Park under OFS; SCP under SLR; NMF SLF under New Mountain; MidCap under Apollo).
- The real defect is the opposite one: rules match on name, so a renamed fund falls out of its group. Eleven CIKs are currently split across two groups (1655887, 1655888, 1807427, 1812554, 1747777, 1889668, 1501729, 1372807, 1987221, 1674760, 1860424). Keying the map on CIK instead of name substring removes this whole class.
- Fragile rules worth tightening even though they do no harm today: very short substrings ("AB", "OHA", "OFS", "SLR", "TCW", "HPS") could catch an unrelated future filer; "SL Investment" (Morgan Stanley) is one letter from "SLR Investment" (SLR).
- The "FS KKR" label also holds a KKR-only fund (KKR Enhanced US Direct Lending Fund-L). Same origination platform, so membership is right; only the label is loose.
- Same manager but a different lending business sits inside three groups: Blackstone Private Real Estate Credit & Income Fund, Franklin BSP Real Estate Debt BDC, Ares Core Infrastructure Fund. Correct by the adviser rule; flag them if the benchmark is meant to be corporate lending only.
- StepStone Private Credit Fund (11,327 rows) mostly holds loans originated by other managers, so it is a group of a different kind from the direct lenders.

## Task 2: borrower merges

Agreement with the first review: 50 of 56. The six differences: rows 2 (I say same borrower), 76 (I am unsure, first said yes), 86, 93, 95, 105 (I say split, first said unsure).

Splits recommended (10):

| n | Split |
|---|---|
| 10 | Certified Collision keeps its two variants; drop bare "audax private credit fund" (filer name) |
| 24 | LSB Industries and LSL Industries are different companies |
| 30 | "capital goods paint", "paint", "wesco" together (Wesco Group); "wesco aircraft" separate |
| 49 | McAfee and McAfee Enterprise separate |
| 56 | "machinery mhe", "mhe", "onpoint" together (OnPoint Group); "onpoint industrial services" separate |
| 86 | bare "media" is an industry label; do not merge with "gas media" |
| 93 | "icon", "instructure" together; "media icon" separate |
| 95 | "dragon ncr voyix" (Dragon Buyer / Candescent) separate from "ncr voyix" |
| 105 | three All States Parts variants together; drop bare "parts" |
| 125 | Dynatect alone; drop the two Audax Credit BDC filer-name variants |

Unsure (10): 3, 5, 25, 36, 52, 53, 76, 112, 124, 137. Rows 36, 76 and 137 each contain a variant that looks like two filing rows run together; re-parse those lines.

Three recurring causes behind the bad merges, each fixable upstream:
1. Filer name leaking into the borrower name (10, 125).
2. A generic leftover word ("parts", "media", "summit", "mechanical", "icon") acting as the merge key after labels are stripped (52, 86, 93, 105, 124).
3. Two adjacent borrowers glued into one name (36, 76, 137).

## Task 3: parser failure patterns

Agreement with the first review: 39 of 46. Differences: 198 and 354 (Golub "Senior loan" should be first lien, not unknown), 269 and 293 ("Equipment Financing" is stated, so unknown is a miss), 335 (section heading says "Senior loans"), 71 (right company, only the label is polluted), 345 (blank spread is acceptable for a fixed-rate PIK note).

| # | Pattern | Rows | Line shape that triggers it | Correct value |
|---|---|---|---|---|
| 1 | PIK 0.00% treated as PIK | 78, 97, 105, 138, 275 (Fidus) | `... Variable Index Spread (S +7.75%) Variable Index Floor (0.50%) Rate Cash 13.34% Rate PIK 0.00% Investment date 10/6/2021 Maturity 10/6/2026` | pik = False unless the PIK rate is above zero |
| 2 | Column header "PIK Rate" treated as PIK | 109, 332 (StepStone) | `... 3M SOFR + 5.00% / 1.00% \| Cash Interest Rate / PIK Rate \| 8.73% \| Maturity Date \| 6/6/2031` | pik = False when only one rate follows the header |
| 3 | Date before the word "Maturity" | 6, 47, 48, 303 (CION) | `CircusTrix Holdings, LLC., Senior Secured First Lien Debt, 7/16/2023 Maturity, 3` and `ESP Associates, Inc. \| Senior Secured First Lien Debt \| 7/24/2028 Maturity 2` | take the date that precedes "Maturity" |
| 4 | Month/year maturity | 151 (Crescent) | `... Interest Rate 11.27% Maturity/ Dissolution Date 09/2025` | 2025-09 (month end) |
| 5 | Maturity differs from the line | 235 (Jefferies) | `... Reference Rate and Spread S + 4.75% Maturity Date 9/15/2031` parsed as 2031-09-05 | 2031-09-15 as filed; check where the 05 came from |
| 6 | Split cash + PIK spread | 194, 301 | `Spread 2.00% Cash + 4.50% PIK \| Total Coupon 11.96%` and `SOFR Spread 8.26% Plus 3.25% PIK Interest Rate 13.66% Plus 3.25 PIK Due 12/31/2025` | 200 + 450 = 650; 826 + 325 = 1151 (parsed blank and 1059) |
| 7 | Three-decimal spread | 218 (PIMCO) | `TK Elevator Midco GmbH Facility B Loan \| SOFR + 2.750% \| 6.947% \| 04/30/2030` | 275 |
| 8 | Spread decimal lost | 267 (Star Mountain) | `Fremont-Wright, LLC First Lien Senior Secured Term Loan LIBOR Spread 9.10% Interest Rate 14.42% Due 12/2/2024` | 910 (parsed 900) |
| 9 | Spread with no reference-rate prefix | 359 (Sixth Street) | `... Initial Acquisition Date 6/08/2021 Reference Rate and Spread 5.75% Interest Rate 10.13%` | 575 |
| 10 | Label "Investment" glued to name | 56, 188, 356 | `Investment Voeller Investment Type Senior Secured Initial Delayed Draw Term Loan Index S+ Spread 4.75%` and `Aerospace & Defense ManTech International CP Investment First Lien Debt Reference Rate and Spread S + 4.50%` | name ends before the column label "Investment" / "Investment Type" |
| 11 | Industry label glued to front of name | 162, 244 (and 71 in the canonical label) | `... Debt Investments Capital Goods Superior Intermediate LLC Investment First Lien - Revolving Credit Facility` and `First Lien Senior Secured U.S. Debt Cannabis Subsero Holdings - Illinois, Inc Facility Type Delayed Draw Term Loan` | strip the filer's industry heading |
| 12 | Start of name lost | 2, 51, 56 | `952 Boston Post Road Realty, LLC and HNA LLC dba Styles International, Term Loan` ; `Contract Datascan, LP, Revolver, Due 11/3/2028` ; `Transportation Salt US Holdco LLC Investment First Lien Debt - Delayed Draw` | keep leading numbers; "Contract" and "Salt US" are part of the names |
| 13 | Pipe and tranche label left in name | 306 (Golub) | `Varinem German Midco GMBH \| One stop 2 \| Non-Affiliated Issuer` | split on the pipe |
| 14 | Parsed name differs from the line by one letter | 135 | `Aramsco, Inc., First lien senior secured loan` parsed as "Aramco, Inc." | Aramsco, Inc. |
| 15 | Entity resolution matches a different company on a shared or near-identical word | 32, 209, 266, 284, 311 | FCM Industries Holdco to AFC Industries; BW Industries to Helix Acquisition (MW Industries); FR Refuel to 4Refuel; Atlas Purchaser to Atlas US Finco; Studio Bidco B.V. to 2045 Studio | keep the parsed name; these are false merges |
| 16 | "Secured Debt" assumed first lien | 86, 88, 148, 174, 191, 302 (Main Street / MSC), 320 (Trinity) | `Nebraska Vet AcquireCo, LLC, Secured Debt 1` and `Under Technologies, Inc. \| Secured Loan 1` | lien rank not stated; use a "secured, rank not stated" value or record the assumption |
| 17 | Golub "Senior loan" not mapped | 198, 354 | `Integrity Marketing Acquisition, LLC, Senior loan 6` | first_lien |
| 18 | Section heading "Senior loans" ignored | 335 (Manulife) | `Senior loans 170.6% \| Trading companies and distributors 19.3% \| M&D Midco, Inc., Term Loan (3 month CME Term SOFR + 5.250%)` | senior / first_lien |
| 19 | "Equipment Financing" not mapped | 269, 293 (Eagle Point Trinity) | `Astranis Space Technologies Corp., Equipment Financing 1` | add an equipment-financing facility type |
| 20 | Fixed-rate PIK labelled "Spread" | 345 (Bain) | `Spindrift Subordinated Debt Spread 13.75% PIK Interest Rate 13.75% Maturity Date 2/19/2033` | no spread; 13.75% is a fixed PIK coupon |

Not a parser fault but visible in the sample: row 56 shows `Interest Rate 946.00%`, a filer typo for 9.46%.

## Where this review is weakest

- **Three group changes rest on recall alone**: Commonwealth Credit Partners to Comvest, Senior Credit Investments to Jefferies Credit Partners, CCS IX to Crescent. Each can be settled by reading the adviser name in one 10-K.
- **APS BDC, LLC**: no idea who manages it.
- **Small or sponsor-holdco borrower names** in task 2. "Keep merged" verdicts on 2, 25 (unsure), 44, 50, 58, 72, 75, 96, 100 and 114 rely on a shared token, not on knowing the company. Verdicts tied to a remembered alias (11, 23, 32, 53, 110, 144) could be wrong if my recall is.
- **Glued names** (36, 76, 137): I cannot tell from the name alone which of the two borrowers the row belongs to.
- **Seniority conventions** (patterns 16 to 18): whether "Secured Debt" should count as first lien is a benchmark design choice, not something the line settles.
- I did not re-judge the 94 borrower clusters or the filing-line fields the first review passed, so errors the first review missed there are still missed.
