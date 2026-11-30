# LenderBench

An open benchmark for two private-credit decisions, built from public SEC filings of business development companies (BDCs):

1. **Lender matching.** For a borrower and quarter, rank 71 lender groups by how likely each is to be *observed* as a new lender. The labels are lenders that reported a loan, not the best lenders to approach.
2. **Loan terms.** For a new loan, predict the spread and maturity as quantiles, and whether it pays interest in kind (PIK).

Paper: [`paper/lenderbench.pdf`](paper/lenderbench.pdf). Preprint with a permanent identifier: [doi:10.5281/zenodo.24774264](https://doi.org/10.5281/zenodo.24774264).

**Summary.** Fitted once on data to 2024, the leading fitted models and Claude Opus with examples land in a narrow band on matching (MRR 0.215 to 0.227), and no fitted model is significantly better than zero-shot Claude Opus (0.198) after correction. Refitted on data to 2025, logistic regression (0.261), Tranche-0.15B (0.256) and LightGBM on history features (0.270) are level with Claude Opus given eight examples drawn from 2022 to 2025 (0.264) and significantly above zero-shot Claude Opus. Tranche-GBM, a gradient-boosted model that also reads the lenders' full reported portfolios, reaches MRR 0.303 against 0.263 for Claude Opus with eight rolling examples (+0.039, significant after correction) when last quarter's filings are in hand. Under strict point-in-time inputs the lead is 0.264 against 0.245 (+0.020) and is not significant after correction. When Claude Opus is also shown a summary of the lenders' holdings it reaches 0.291, and the remaining lead (+0.012) is not significant. Tranche-GBM is released as code, not weights. On loan spreads the counterpart model, Tranche-Terms-GBM, has a pinball loss of 21.1 (error 63 bps) against 23.4 (67 bps) for Claude Opus shown the same filings information (significant after correction, adjusted p = 0.03) and 25.9 for Claude Opus with rolling examples; under strict point-in-time inputs the lead over Claude (23.3 against 24.7) is not significant.

## Data

2.04 million schedule-of-investment rows from 204 filers, resolved into 14,349 borrowers and 91 lender groups. Train to end 2024, validation 2025, test 2026.

| Table | Rows | Train / validation / test |
|---|---|---|
| `data/matching.parquet` | 9,269 borrower-quarter events (9,025 with a candidate lender) | 5,018 / 2,815 / 1,192 with a candidate lender |
| `data/terms.parquet` | 21,309 new loans (16,449 from candidate lenders) | 8,570 / 5,508 / 2,371 from candidate lenders |

A first report counts as a new loan only when the same fund filed in the previous quarter without the borrower. See [`DATA_CARD.md`](DATA_CARD.md) for columns, construction and limits.

## Main results

**Lender matching** (all 1,192 test events; MRR is the mean reciprocal rank of the first correct lender)

| Model | Runs | Top-1 | Top-10 | MRR | USD per 1M decisions |
|---|---|---|---|---|---|
| Popularity, recent quarters | 1 | 0.093 | 0.440 | 0.210 | – |
| Logistic regression | 1 | 0.106 | 0.433 | 0.215 | under 0.001 |
| ModernBERT-base | 5 | 0.102 | 0.452 | 0.215 ± 0.008 | 0.14 |
| ModernBERT-large | 3 | 0.089 | 0.451 | 0.201 ± 0.009 | 0.30 |
| Tranche-0.15B + domain pre-training (ablation) | 5 | 0.107 | 0.442 | 0.216 ± 0.004 | 0.14 |
| **Tranche-0.15B** (ModernBERT-base hybrid) | 3 | 0.108 | 0.438 | 0.216 ± 0.001 | 0.14 |
| **Tranche-2B** (Qwen3.5-2B, LoRA) | 3 | 0.108 | 0.444 | 0.219 ± 0.007 | 1.78 |
| ModernBERT-base + domain pre-training | 3 | 0.106 | 0.470 | 0.224 ± 0.006 | 0.14 |
| LightGBM on lending-history features | 1 | 0.108 | 0.498 | 0.227 | 0.001 |
| Claude Haiku 5.5, zero-shot | 1 | 0.079 | 0.370 | 0.186 | 74 |
| Claude Sonnet 5.5, zero-shot | 1 | 0.070 | 0.422 | 0.182 | 772 |
| Claude Opus 5.5, zero-shot | 1 | 0.087 | 0.411 | 0.198 | 1,312 |
| Retrieval only (the same 8 examples, no LLM) | 1 | 0.071 | 0.402 | 0.175 | – |
| Claude Haiku 5.5, 8 retrieved examples | 1 | 0.085 | 0.406 | 0.193 | 114 |
| Claude Sonnet 5.5, 8 retrieved examples | 1 | 0.092 | 0.436 | 0.205 | 985 |
| Claude Opus 5.5, 8 retrieved examples | 1 | 0.114 | 0.451 | 0.226 | 1,946 |

**Lender matching, refit and Tranche-GBM** (all 1,192 test events, MRR; models fitted on events to 2025 unless stated)

| Model | MRR | Note |
|---|---|---|
| Claude Opus 5.5, zero-shot | 0.198 | |
| Logistic regression, refit | 0.261 | 0.215 fitted to 2024 |
| Tranche-0.15B, refit | 0.256 | 0.216 fitted to 2024; 3 seeds |
| LightGBM on history features, refit | 0.270 | 0.227 fitted to 2024 |
| Claude Opus 5.5, 8 examples drawn from 2022 to 2025 | 0.264 | 0.226 with examples to 2024 |
| Claude Opus 5.5, 8 rolling examples (from every earlier quarter) | 0.263 | Hit@10 0.472 |
| Claude Opus 5.5, 8 rolling examples + a summary of lenders' holdings | 0.291 | Hit@10 0.573; cold borrowers 0.321, warm 0.250 |
| History features only, same refit as Tranche-GBM | 0.271 | |
| **Tranche-GBM**, yearly refit | **0.303** | Hit@10 0.567; cold borrowers 0.333, warm 0.257 |
| Tranche-GBM, quarterly refit | 0.300 | |
| *Strict point-in-time:* Claude Opus 5.5, 8 rolling examples | 0.245 | |
| *Strict point-in-time:* Tranche-GBM, yearly / quarterly refit | 0.261 / 0.264 | |

Tranche-GBM is a gradient-boosted (LightGBM) classifier over (event, candidate lender) pairs with 51 features built from new-loan events and from the lenders' full reported portfolios. The main additions are a holdings name model (logistic regression on name n-grams that predicts which lenders have held a borrower, fitted on about 14,000 borrowers), lender portfolio size and growth, overlap with the borrower's existing lenders, and name similarity to each candidate's portfolio. Settings were chosen on 2025 and frozen; 2026 was scored once. A full refit takes 69 seconds on a laptop CPU, with no GPU.

- **Refit comparison.** None of the three refitted models (0.261, 0.256, 0.270) differs significantly from Claude Opus with examples to 2025 (0.264). All three are significantly above zero-shot Claude Opus (0.198) by 0.058 to 0.073 (Holm-adjusted p = 0.002).
- **Main setting (previous quarter's filings in hand).** Tranche-GBM is ahead of Claude Opus with rolling examples by +0.039 (95% borrower-clustered interval 0.021 to 0.058, Holm p = 0.003), of zero-shot Claude Opus by +0.105 (0.082 to 0.127), and of history features only under the same refit by +0.032 (0.019 to 0.044). All three are significant after correction. Claude Opus with examples to 2025 scores 0.264, so extending its examples did not close the gap.
- **Strict point-in-time (only filings public before the quarter began).** Tranche-GBM is ahead of Claude Opus under the same restriction by +0.020 (0.002 to 0.038); this is not significant after correction (Holm p = 0.10). The lead is significant only in the main setting.
- **The same information for Claude.** Tranche-GBM reads the full holdings history (about half a million rows); in the runs above Claude got the borrower name, the existing lenders and eight retrieved examples. When the prompt also carries a summary of the holdings (each candidate's book size, recent additions and new-lender events; the already-held borrowers with the most similar names and who held them; what the existing lenders hold of this borrower), Claude Opus scores 0.291. Tranche-GBM's lead is then +0.012 (−0.006 to 0.029, Holm p = 0.60): not significant. That run cost about $5,650 per million decisions and was not repeated under strict point-in-time inputs.
- **Chosen after earlier results.** The feature ideas came after the test results of the earlier models were known, though every choice among them was made on 2025.
- **Ablation.** Removing all name-based additions costs 0.025 MRR; removing the holdings name model alone costs 0.009. A ranking objective, recency sample weights and a frozen general-purpose sentence embedding of names (BGE-small) did not help.
- **Look-alike names.** In 150 test events (12.6%) a new lender already held a similarly named borrower record the quarter before. About a third of a sample of 40 were the same company under two names, so roughly 4% of test events are entity-resolution leftovers. Tranche-GBM and Claude both find these events easy (0.546 and 0.543). With them removed, the lead over Claude is +0.045 (0.024 to 0.064).

**Loan terms** (945 sampled test rows with a spread; PIK on 1,000 sampled rows, 36 PIK loans)

| Model | Spread error (bps) | Spread pinball loss | PIK AUROC |
|---|---|---|---|
| Previous-quarter market level | 102.2 | 34.90 | 0.55 |
| **Tranche-Terms-0.15B** | 96.7 | 31.68 | 0.68 |
| ModernBERT-large | 93.8 | 31.07 | 0.67 |
| LightGBM | 86.9 | 30.76 | 0.60 |
| Claude Opus 5.5, zero-shot | 90.2 | 33.16 | 0.73 |
| Claude Sonnet 5.5, 8 retrieved examples | 88.3 | 31.31 | 0.68 |
| Claude Opus 5.5, 8 retrieved examples | 82.9 | 29.75 | 0.79 |
| Claude Opus 5.5, 8 rolling examples | 73.8 | 25.85 | 0.80 |
| Claude Opus 5.5, 8 rolling examples + the borrower's loans | 67.4 | 23.42 | 0.83 |
| **Tranche-Terms-GBM**, yearly refit | 64.4 | 21.51 | 0.87 |
| **Tranche-Terms-GBM**, quarterly refit | **62.9** | **21.07** | 0.86 |
| *Strict point-in-time:* Claude Opus 5.5, 8 rolling examples + the borrower's loans | 71.8 | 24.68 | 0.85 |
| *Strict point-in-time:* Tranche-Terms-GBM, quarterly refit | 69.5 | 23.25 | 0.77 |

The rows down to "8 retrieved examples" are fitted on, or draw examples from, data to 2024. "Rolling" examples come from every earlier quarter. "+ the borrower's loans" means the prompt also holds the borrower's existing loans, the lender's recent pricing against the market, and the loan size, which is the information Tranche-Terms-GBM reads. Only that last prompt includes the loan size, which the fitted models always see and which is worth 1.74 pinball points to Tranche-Terms-GBM, so comparisons with the other Claude prompts favour the fitted models to that extent.

Tranche-Terms-GBM is LightGBM quantile regression (and a classifier for PIK) on the loan's description plus 45 features from report dates before the loan's quarter: the borrower's existing loans with this lender and with others, the lender's recent new-loan spreads against the market median, and market and industry levels. It does not read the borrower name. Settings were chosen on 2025 and frozen; 2026 was scored once. A yearly refit takes about 25 seconds on a laptop CPU.

- **Main setting.** Tranche-Terms-GBM (quarterly refit) is 4.78 pinball points below Claude Opus with rolling examples (95% borrower-clustered interval 2.76 to 6.90, Holm p = 0.002) and 2.35 below Claude Opus given the same information (0.47 to 4.33, Holm p = 0.028). With a yearly refit the second lead is 1.90 (0.05 to 3.90, Holm p = 0.044).
- **Strict point-in-time.** The lead over Claude Opus with the same information is 1.44 (−0.34 to 3.25, Holm p = 0.23): not significant. On the PIK flag Claude is nominally ahead there (0.85 against 0.77, 36 PIK loans).
- **Where the gain comes from** (full test split, yearly refit, pinball 21.49). Without the added features the model scores 23.77; with them but fitted only to 2024 it scores 24.19. Removing the borrower's existing loans costs 2.35 and removing the loan size 1.74.
- **Checks.** Features are unchanged when a loan's own quarter and all later data are deleted. The 2026 score (21.08 on the full split) is no worse than the 2025 score the settings were chosen on (21.36). The untuned starting settings score 22.15. The added features help in each of 2024, 2025 and 2026 (by 4.61, 3.35 and 2.42).
- **One change after the first test score.** An input (the number of the lender's funds in the loan) was dropped because it is not a task input; this moved the score by 0.2.

Costs are for batched scoring on a fully used GPU; one request at a time costs $5.50 (Tranche-0.15B) and $31 (Tranche-2B) per million. Claude costs are batch-interface spend. "8 retrieved examples" means the prompt also contains the eight most similar financings from the training period (2022–2024) with their outcomes.

What the results show:

- Fitted once on data to 2024, the strongest methods that use past outcomes land in a narrow band on matching, MRR 0.215 to 0.227: logistic regression, the encoders, both Tranche models, LightGBM on history features, and Claude Opus with eight retrieved examples.
- Zero-shot Claude Opus scores 0.198. Most trained models are nominally 0.017 to 0.029 higher (ModernBERT-large +0.003; LightGBM on name features is slightly lower, 0.196), but no difference is significant after Holm correction (Tranche-0.15B +0.018, interval −0.002 to 0.038; Tranche-2B +0.021, interval 0.003 to 0.038, adjusted p 0.43).
- No trained model is significantly different from Claude Opus with examples (Tranche-0.15B −0.010, Tranche-2B −0.008, LightGBM-history +0.001).
- A neural model is not required. Tranche-0.15B is +0.001 above logistic regression; a larger encoder and a 2B language model add nothing significant.
- What separates the methods is cost and speed: $0.14 (Tranche-0.15B) and $1.78 (Tranche-2B) per million decisions against $1,312 to $1,946 for Claude Opus (about $5,650 with the holdings summary in the prompt); 20 ms and 111 ms against 1.8 s.
- Refitting matters more than model choice among these methods. Fitted on data to 2025 instead of 2024, logistic regression scores 0.261 on 2026 (was 0.215), Tranche-0.15B 0.256 (was 0.216) and LightGBM on history features 0.270 (was 0.227). Claude Opus with examples extended to 2025 scores 0.264 (was 0.226), so none of the three differs significantly from it; all three are significantly above zero-shot Claude Opus by 0.058 to 0.073 (adjusted p = 0.002).
- Tranche-GBM, which also reads the lenders' full portfolios, is the most accurate matching model in the paper: MRR 0.303 against 0.263 for Claude Opus with rolling examples in the main setting (significant after correction), and 0.264 against 0.245 under strict point-in-time inputs (not significant). On the two complete test quarters alone (1,161 events; the 31 events of 2026Q3 come from the only three funds that had filed by the data cut-off) it scores 0.296 against 0.255, +0.041, still significant; point-in-time 0.254 against 0.234, not significant. With a summary of the holdings in its prompt Claude Opus reaches 0.291, and the lead (+0.012) is no longer significant; see the Tranche-GBM notes above.
- In a strict point-in-time test (inputs limited to filings already public on the first day of the quarter), recent popularity falls from 0.210 to 0.177; Tranche-0.15B (0.219) and logistic regression (0.217) do not move.
- Tranche-GBM is cheap to run as well as to refit (laptop CPU, 4 threads): 782 complete borrower rankings per second in a batch (each ranking scores 71 candidates with five boosted models), about $0.07 per million rankings at an assumed $0.20 per hour for a 4-vCPU machine, and 2.5 GB peak memory. A single request takes about 21 ms if the quarter's lender state is kept in memory; that figure is an estimate, because the research code recomputes the state on every call (0.7 s). A full rebuild took 56 to 69 s.
- Accuracy is low in absolute terms: the observed lender is in the top ten about half the time. This is an analyst's shortlist, not an automatic decision.
- On spreads, among methods limited to data to 2024, Claude Opus with retrieved examples has the lowest error (pinball loss 29.75 against 30.76 for LightGBM); the differences from the trained models are not significant, and no trained model is significantly different from zero-shot Claude Opus either.
- With recent outcomes and the borrower's existing loans, Tranche-Terms-GBM is the most accurate spread model in the paper (pinball 21.07, error 62.9 bps), significantly ahead of Claude Opus given the same information in the main setting (23.42) and not significantly ahead under strict point-in-time inputs. Claude improves a great deal with the same information: from 29.75 to 23.42.
- No method predicts the PIK flag well, and the methods cannot be ranked on it. PIK loans are 3% of new loans, and the comparison rests on 36 positive cases. Tranche-Terms-GBM and Claude Opus with the borrower's loans reach AUROC 0.86 and 0.83 in the main setting, and 0.77 and 0.85 under strict point-in-time inputs.
- Among the base-protocol methods, a simple recency rule is the best single method for borrowers that already have lenders, when last quarter's filings are in hand. (Tranche-GBM scores 0.258 on warm borrowers in the same setting, against 0.246 for the rule in the base table.)

**These numbers replace an earlier build.** A model review of the validation sheets found three data defects (lender groups keyed on fund names, first filings of a fund counted as new loans, and a PIK flag set by a column heading). They are fixed here. Before the fix, trained models looked significantly better than zero-shot Claude on matching and far better on the PIK flag; neither result survived. The review files are in `validation/`.

New result files for the refit and Tranche-GBM: `results/improved_model.json` (Tranche-GBM scores, paired tests and feature importance on 2026), `results/improved_checks.json` (feature-group ablations and the look-alike-name check), `results/refit_tests.json` (paired tests for the refit comparison with Claude), `results/improved_model_2025.json` (the development year, 2025) and `results_pit/improved_model.json` (strict point-in-time). Each `improved_model.json` also holds the same scores and tests on the two complete quarters. `results/complete_quarters.json` gives every model's score with and without 2026Q3, and `results/tranche_gbm_ops.json` the rebuild and scoring measurements for Tranche-GBM. For Tranche-Terms-GBM: `results/terms_improved.json` (scores and paired tests on 2026; `results_pit/terms_improved.json` for strict point-in-time), `results/terms_improved_ablation.json` and `results/terms_improved_checks.json` (leakage, other years, settings and seeds). Its per-row predictions are in `results/terms/improved_*`, and the two new Claude runs in `results/terms/llm_claude-opus-5-5-fewshot8-rolling` and `...-rolling-ctx`.

`results/lowdata_matched_steps.json` holds a check on the low-data runs of the plain encoder (`lowdata_matched_steps.sh`): with the number of training steps matched to the full-set runs it scores 0.172 / 0.186 / 0.209 at 300 / 1,000 / 3,000 events, against 0.168 / 0.178 / 0.182 with the five passes used elsewhere, so its low score at 3,000 events was training budget, not data.

Every run's metrics and per-row predictions are in `results/`, including low-data runs, ablations and Claude with retrieved examples in the prompt (`llm_*-fewshot8`); `results/REPORT.md` has all tables, `results/paired_tests.json` the row-level significance tests and `results/review_analysis.json` the clustered tests, by-quarter scores, PIK precision, interval calibration, cost assumptions and the point-in-time results (`results_pit/`); `results/fewshot_analysis.json` has the Claude-with-examples scores, tests and the retrieval-only control.

## Trained models

The weights are on Hugging Face. `tranche.py` loads them and scores new inputs. Tranche-GBM and Tranche-Terms-GBM are the exceptions: they are released as code (`improve.py`, `terms_improve.py` and the scripts listed under Layout), not as weights, because a full refit takes about a minute or less on a laptop CPU.

| Model | Task | Test score | Weights |
|---|---|---|---|
| [`areevai/tranche-0.15b`](https://huggingface.co/areevai/tranche-0.15b) | Lender matching; ModernBERT-base hybrid, 150M parameters | MRR 0.215 | Paper run, seed 0 |
| [`areevai/tranche-2b`](https://huggingface.co/areevai/tranche-2b) | Lender matching; Qwen3.5-2B LoRA adapter | MRR 0.228 | Paper run, seed 2 (best validation score) |
| [`areevai/tranche-terms-0.15b`](https://huggingface.co/areevai/tranche-terms-0.15b) | Loan terms; pre-trained ModernBERT-base | Spread pinball 32.28 | Paper run, seed 0 |
| [`areevai/lenderbench-hybrid-pretrained`](https://huggingface.co/areevai/lenderbench-hybrid-pretrained) | Ablation: Tranche-0.15B with domain pre-training | MRR 0.215 | Paper run, seed 0 |
| [`areevai/modernbert-base-bdc-pretrained`](https://huggingface.co/areevai/modernbert-base-bdc-pretrained) | Ablation: the domain pre-trained encoder | – | Paper run |

Tranche is the name of the models we release; the number is the parameter count. The names mark what is released as weights, not the most accurate method: Tranche-0.15B is not distinguishable from logistic regression, Tranche-2B is not significantly better than Tranche-0.15B, and Tranche-Terms-0.15B is behind LightGBM on spreads. The most accurate matching model in the paper is Tranche-GBM (code only): MRR 0.303 against 0.263 for Claude Opus with examples in the main setting; the lead is not significant under strict point-in-time inputs, nor when Claude is shown a summary of the holdings (0.291). The most accurate spread model is Tranche-Terms-GBM (code only): pinball loss 21.07 against 23.42 for Claude Opus with the same information in the main setting, not significant under strict point-in-time inputs.

Scores are for the single released checkpoint on the full test split, so they differ slightly from the seed means in the tables above. The built tables are also at [`areevai/lenderbench`](https://huggingface.co/datasets/areevai/lenderbench).

```python
from tranche import Tranche
Tranche("areevai/tranche-0.15b").rank("Acme Software Holdings, LLC", "2026Q2", existing_lenders=["Ares"])[:5]
```

`export_weights.py` turns a finished training run into such a folder and checks that it reproduces the run's test predictions.

## Reproduce

```bash
pip install -r requirements.txt

# 1. Raw SEC files (sec.gov requires a declared contact)
SEC_USER_AGENT="Your Org contact@your-domain" ./download_bdc.sh
python audit_bdc.py --no-download

# 2. Build the tables (the built tables are already in data/)
python build_dataset.py

# 3. Baselines and models
python baselines.py matching
python baselines.py terms
python train_encoder.py --task matching --name mbert-base-hybrid_s0 --model answerdotai/ModernBERT-base --config name+inc --stack-lr --seed 0
python train_encoder.py --task terms --name mbert-base_full_s0 --model answerdotai/ModernBERT-base --config full --seed 0

# 4. History-feature and graph baselines, strict point-in-time variant
python baselines_history.py
python build_pit.py
LM_DATA=data_pit LM_RESULTS=results_pit LM_LAG=1 python baselines.py matching
LM_DATA=data_pit LM_RESULTS=results_pit LM_LAG=1 python baselines_history.py

# 5. Report and extra analyses
python report.py
python analysis_review.py
python analysis_fewshot.py   # Claude-with-examples tables; reads saved replies, no API calls

# 6. Tranche-GBM, refit tests and checks (CPU only)
#    needs data/holdings.parquet (from the Hugging Face dataset, or from build_dataset.py)
python refit_tests.py                                                       # refitted models against the Claude runs
python improve.py dev --sets base,seg,port,ovl,name,deal,ind --oof group    # development: fit to 2024, score 2025
CUT=2025 python improve_final.py                                            # frozen configuration on the development year
python improve_final.py                                                     # frozen configuration on 2026
LM_DATA=data_pit LM_RESULTS=results_pit LM_LAG=1 python improve_final.py    # the same under strict point-in-time inputs
python improve_checks.py                                                    # ablations and the look-alike-name check
python analysis_complete_quarters.py                                        # every model on 2026Q1-Q2 only
python improve_ops.py rebuild && JOBS=4 python improve_ops.py score         # Tranche-GBM rebuild time, memory, latency and throughput
#    Claude with wider example pools: set LM_FS_POOL=trainval (examples to 2025) or LM_FS_POOL=rolling before eval_claude.py

# 7. Tranche-Terms-GBM (CPU only; needs data/holdings.parquet)
python terms_improve.py val                                                 # development: settings chosen on 2025
python terms_improve.py test                                                # frozen settings on 2026, with paired tests against the stored Claude runs
LM_LAG=1 LM_RESULTS=results_pit python terms_improve.py test                # the same under strict point-in-time inputs
python terms_improve_checks.py                                              # leakage, other years, settings and seeds
#    Claude with the same information: LM_FS_POOL=rolling LM_TERMS_CTX=1 before eval_claude.py --task terms --fewshot 8
#    and for matching: LM_FS_POOL=rolling LM_MATCH_CTX=1 before eval_claude.py --task matching --fewshot 8
```

`final_aws1.sh` and `final_aws2.sh` are the exact run queues used for the paper (one NVIDIA A10G each). `eval_claude.py` runs the Claude comparison through the batch interface and needs `ANTHROPIC_API_KEY`.

## Layout

| Path | Contents |
|---|---|
| `build_dataset.py`, `resolve*.py`, `er_apply.py` | Parsing, normalisation and borrower matching |
| `er_review/` | The borrower-matching audit: inputs, reviewer verdicts and evaluation |
| `baselines.py`, `baselines_history.py` | Heuristics, logistic regression, LightGBM, history features, co-lending graph |
| `build_pit.py`, `data_pit/`, `results_pit/` | Strict point-in-time variant: inputs limited to filings already public |
| `rolling_eval.py`, `results_refit/` | Refit check: models fitted on all events before each target year (`LM_REFIT=1` for the encoder) |
| `analysis_review.py` | Clustered tests, by-quarter scores, routing, PIK precision, interval calibration, cost |
| `analysis_fewshot.py` | Claude with 8 retrieved examples: scores, clustered tests, retrieval-only control |
| `improve.py` | Tranche-GBM: features from new-loan events and lender portfolios, the holdings name model, and the pair classifier; development on 2025 |
| `improve_extra.py` | Further Tranche-GBM features (the holdings name models, how widely held a lender's names are); imported by the other scripts |
| `improve_final.py` | The frozen Tranche-GBM configuration with yearly and quarterly refit, and the paired tests against Claude; environment variables select the development year or point-in-time inputs |
| `improve_checks.py` | Checks on the frozen model: feature-group ablations and the look-alike-name check |
| `analysis_complete_quarters.py` | Matching scores on the two complete test quarters only, from the stored predictions |
| `improve_ops.py` | Operational measurements for Tranche-GBM: rebuild time and memory, batch throughput, single-request latency |
| `terms_improve.py` | Tranche-Terms-GBM: loan-terms features from the holdings table before the loan's quarter, quantile models for spread and maturity, a PIK classifier, yearly and quarterly refit, and the paired tests against Claude |
| `terms_improve_checks.py` | Checks on Tranche-Terms-GBM: leakage by truncation, the gain of the added features in 2024, 2025 and 2026, sensitivity to settings, seeds |
| `refit_tests.py` | Paired tests for the refit comparison (refitted models against Claude Opus with examples to 2025 and zero-shot) |
| `validation/` | Model reviews of 150 sampled borrower groups, 373 sampled filing lines and the lender-group mapping, which led to the rebuild |
| `train_encoder.py`, `pretrain_mlm.py` | Encoders, the hybrid, LoRA fine-tuning, domain pre-training |
| `tranche.py`, `export_weights.py` | Load and use the released weights; export and check a trained run |
| `eval_claude.py`, `eval_llm.py` | Hosted and local language-model evaluation |
| `results/` | Metrics, per-row predictions and run metadata for every run, including `improved_model.json`, `improved_checks.json`, `refit_tests.json` and `improved_model_2025.json` (`results_pit/improved_model.json` for the point-in-time run) |
| `paper/` | Paper source, figures and PDF |

## Limits

- The labels are observed lenders, not the best lenders: declined, losing and non-BDC lenders are not visible.
- Claude was evaluated in a few set-ups (zero-shot; eight retrieved examples to 2024, to 2025 and rolling; and, for Claude Opus only, rolling examples plus holdings information), each with one prompt design at low reasoning effort (loan terms on a sample of 1,000 test rows). The retrieval set-up was not tuned; a better retriever or higher reasoning effort can be expected to do better. Claude was given holdings information in one prompt design per task; for matching that is a summary, not the table Tranche-GBM reads, and it was not repeated under strict point-in-time inputs. The other loan-terms prompts omit the loan size that the fitted models use.
- The test period is two full quarters of 2026 plus 31 events from a third. That is too short to settle the point-in-time comparison between Tranche-GBM and Claude.
- Tranche-GBM and Tranche-Terms-GBM were designed after earlier test results were known. Their settings were chosen on 2025 and 2026 was scored once, but the ablations and the look-alike-name check were run afterwards. About 4% of test events are a company filed under two names that entity resolution did not merge, which inflates the scores of every method that reads names.
- Extraction, borrower matching and lender grouping were audited by language-model reviewers; about 10% of borrower names are clipped by the parser.
- The PIK flag is extracted by rules and is the least reliable label.
- Nothing here is financial advice.

## Licence

Code: MIT. Derived data tables: CC BY 4.0. The source SEC data sets are U.S. government works.

## Citation

```bibtex
@misc{palanisamy2026lenderbench,
  title  = {LenderBench: Benchmarking Specialized Decision Models for Private Credit},
  author = {Palanisamy, Sathish Kumar},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.24774264},
  url    = {https://doi.org/10.5281/zenodo.24774264},
  note   = {MindGryd Software Private Limited}
}
```
