# M16 — field-specific monetary ranking and cross-source transfer
Research only; no production changes, runtime LLM, raw receipt/label/cache/model exports, or ReceiptBench training.

## Sealed new cohort
Reconstruct M15 entire visual/label family screening, compare exact prior seal and quarantine, and exclude all 36 prior selections (including 6 privacy exclusions). Freeze 48 new components across 8 document types from the remaining 1,704 eligible; 7 local OCR contact-pattern exclusions, 41 scored, 1,656 untouched eligible under the same grouping. No claims of independent merchant or comprehensive privacy/redaction. Same pinned author release/archives, no standardized fields used as original. Strict supplier original total labels not individually verified printed.

## Train-only CORD actual OCR
72 actual Indonesian CORD M7 English OCR train receipts, 24 prior DEVELOPMENT receipts. Source rights-cleared CORD, exact cache hashes in result. No CORD held or ReceiptBench data used in training/calibration. Candidate generation strict decimal/integer printed token only, same-row cues (total, strong payable label, negative field, ID, currency), adjacent row cues, geometry, possible same-position cross-view corroboration. No inferred arithmetic values. 471 candidate examples, 29 gold positive, 26 numeric features. Conventional weighted logistic, histogram tree and within-document pairwise logistic. Freeze all cuts from development F1 before target OCR; selected logistic .8 score and .04 margin. Development selected 9/9 correct accepted, but one-sided 95% upper error 28.3%, no 5% gate. Relative pair rank score is not calibrated probability.

## Actual ReceiptBench transfer
| Method | Total F1 | Correct / accepted |
|---|---:|---:|
| Prior handwritten | 22.78% | 9/38 |
| Fixed M15 structural | 41.98% | 17/40 |
| New weighted linear full | 34.57% | 14/40 |
| New pairwise full | 19.75% | 8/40 |
| New tree full | 9.88% | 4/40 |
| Dev-selected linear | 24.00% | 6/9 |
| Fixed M15 selective | 23.53% | 6/10 |
| M7 prior trained linear full (posthoc diagnostic only) | 24.69% | 10/40 |

M15 → new linear full: 3 rescues, 6 regressions; paired 2,000 family bootstrap delta 95% [-22.22,+7.41] pp. No promotion; selected linear 3/9 wrong, upper error65.5%. Strict candidate reach 28/41, prior M7 extended observed joins also 28/41; monetary ranking and acquisition both matter. M15 dates 20/26 predicted correct (F1 59.70%), merchant 3/41 (7.32%), candidate reach26/41 and12/41, unchanged. Mean actual OCR 1.03s block +1.52s sparse, zero failed OCR calls. This is not named frontier or raw image end-to-end KIE parity, only matched conventional/heuristic baselines.
Next: protect source-transfer invariant; prioritize alternative OCR acquisition at observed monetary labels and source-layout cues, retain M15 strong baseline when learned ranker fails, validate per-field confidence. Low merchant candidate coverage and bad rank suggest observed header structure and exact seller span retrieval rather than more universal weights. Use new sealed groups and source-specific ordinal date vs original literal, not inferred normalized date. Cross-source training only where rights permit.
Reproduce: same M15 private fingerprints/inputs and prior M7 private train/dev; `PYTHONPATH=<prior research modules> python m16.py <ReceiptBench> <CORD old> <CORD new> <ReceiptQA> <KORIE> <M15 cache> <M16 cache> <tessdata> <M7 cache>`. Three unit test methods, exact original aggregate cached replay, source/selection seal checked. Posthoc paired/M7 diagnostics added without changing earlier results. Aggregate JSON only.
