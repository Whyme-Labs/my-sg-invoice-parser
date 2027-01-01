# M4 — Multi-field actual OCR on CORD v2

## Scope

CPU-only receipt field extraction for five printed values: total, subtotal, tax, cash paid and change. Existing production parser, billing, deployments and tax APIs unchanged. Uses local Tesseract 5.5.0, English data; Tesseract itself is not a non-neural OCR claim. Zero LLM or paid calls. No inferred unprinted total/tax/change and no automatic accounting.

Same pinned author CORD-v2 files and checksums as M0, re-downloaded after scratch reset. M0 already evaluated the reference transcript modality, so M4 provides **new actual OCR observations, not an independent new source or blind merchant holdout**. Retain M0 exact full-text/digit-masked-template cross-split quarantine (14 rows, 195 train/96 validation/95 test); stable hash order and one example per exact masked template per sampled split selects 32 dev and 48 held rows before OCR. Near templates, merchant identity, and label completeness not established. The selection and target vectors are sealed with aggregate hashes in results.json. Train five structural logistic heads on the 195 reference training rows using M0's observable text, geometry and printed candidate amounts. No train-image or test-label fitting. Development candidate thresholds and variant policies were persisted prior to first held OCR and reproduced identically from the cache.

## Variants

Handwritten rules, reference transcription ranking as ceiling, actual PSM6 single-view structural ranking, optional printed-value arithmetic support, fixed full-image PSM6+autocontrast/resized PSM4 with cross-view score bonus grid, and adaptive extra view selected from total confidence/margin triggers with mean dev budget <=1.5 calls. Both views evaluated offline once per held row for counterfactual comparison; timings and counts only include the indicated variant's selected views (the reference is not an OCR call). Shared field thresholds (each field calibrated separately) maximize dev F1, tie-break toward higher thresholds; variant tuning maximizes dev macro then micro F1 with tie-break toward fewer errors and calls. Arithmetic is an optional bounded score bonus when already observed top-four candidates corroborate total=subtotal+tax or cash=total+change. No values introduced, no hard equation or inferred amount. Discounts, rounding, tax-inclusive values and source annotation conventions can invalidate these relations, so never treat them as proof.

## Actual held results

48 receipts; 154 non-null parsed label fields across 240 possible fields (86 absent/unparseable, not necessarily absent on paper). A field without label is not financial truth. Exact complete record compares the five-field vector including nulls; present-field-only exact is also reported in JSON. F1 counts all accepted unlabeled values against precision (separately report disagreement with a known label). No merchant or customer IDs, original texts, images, model files, raw predictions or OCR cache are committed.

| Variant | Macro F1 | Micro F1 | Exact complete record | Correct labeled fields /154 | Wrong known-label values | Outputs without labels | OCR calls | Mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference transcripts |92.4%|92.3%|32/48|144|3|11|0|0*|
| Actual handwritten |19.0%|20.4%|2/48|23|46|3|48|1.206|
| Actual structural single |26.0%|27.1%|7/48|31|41|3|48|1.206|
| Single + arithmetic |25.9%|26.9%|7/48|29|30|3|48|1.206|
| Fixed two-view structural |25.7%|27.2%|4/48|28|22|2|96|1.790|
| Fixed two-view + arithmetic |28.1%|28.8%|6/48|30|22|2|96|1.790|
| Adaptive + arithmetic |27.8%|28.6%|8/48|32|33|5|61|1.351|

* Reference timing excludes extraction and ranking and is not a latency comparison. Actual timings cover OCR and candidate scoring, not initial image decode, policy selection, or downstream processing. Two-view arithmetic and adaptive are different threshold/bonus choices; avoid claiming a causal superiority based solely on the dev-selected policy. Per-field fixed 0.65-cut ablation also included.

Field-level F1:

| Variant | Total | Subtotal | Tax | Cash | Change |
|---|---:|---:|---:|---:|---:|
| Reference |92.3%|90.9%|92.7%|89.9%|96.4%|
| Single structural |28.2%|42.9%|17.4%|22.7%|19.0%|
| Fixed two + arithmetic |28.1%|46.5%|25.0%|24.4%|16.7%|
| Adaptive + arithmetic |29.0%|45.0%|17.4%|24.5%|23.3%|

**Negative result:** severe true-image OCR candidate loss. Reference candidates contain all 154 known values; actual primary covers 52/154, both views 64/154. Therefore no reranker using only these candidates can reach the transcript ceiling. Adaptive makes 35 fewer calls than fixed two, but its modest complete-record gain comes with 33 known-label wrong values vs 22, unacceptable for accounting. Dev macro F1 52.7% vs held 27.8% adaptive indicates strong transfer uncertainty. No release. The printed numeric candidate diagnostic reports only 3/90 union-missing labeled values at one-digit substitution distance from a present candidate, and just 1/1/5 missing values at factor 10/100/1000 respectively (overlap allowed, not verified OCR fixes). Post-hoc 16-development-row probe: 27/59 primary candidate reach, M3 geometry repairs 28/59, primary + sparse-text PSM11 34/59, all 35/59. Of 134 digit-bearing primary words, 30 were not parseable as isolated amounts; these include non-monetary tokens and are not all actual monetary misses. Sparse OCR is a promising next acquisition policy and should be evaluated on a genuinely new cohort, not retrospectively on these held rows. Next invest in image recognition, layout/region segmentation, numeric candidate reachability and source diversity before optimizing ranking or LLM parity.

See SOURCES.md for source intake; FATURA v2 is promising for synthetic invoice/template generalization, not actual receipts. Real Malaysian/Singapore multilingual evaluation still missing.

## Reproduction

Use Python 3.12, pyarrow 25.0.1, sklearn 1.8.0, Pillow 13.0.0, Tesseract 5.5.0. From research/receipt-heuristics:

```
python test.py && python test-sroie.py && python test_m2.py && python test_m3.py && python test_m4.py
sh fetch-cord.sh /authorized/local/cord
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m4.py /authorized/local/cord /authorized/local/m4 collect > results-new.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python m4.py /authorized/local/cord /authorized/local/m4 replay > replay.json
cmp results-new.json replay.json
python m4_diagnostics.py /authorized/local/m4/private-cache.json > diagnostics-new.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m4_probe.py /authorized/local/cord > probe-new.json
```

101 assertions (59 earlier + 42 M4), including label mutation independence, candidate conservation, no unprinted derivation, multiple-view failure preservation, missing-label counts, thresholds and timing/call accounting. Cached aggregate replay byte-identical (actual OCR observations run once; independent OCR timing naturally varies); post-hoc dev probe uses 16 pre-frozen dev rows, reruns only development OCR for diagnosis. Never commit private-cache.json, source receipts or model artifacts.
