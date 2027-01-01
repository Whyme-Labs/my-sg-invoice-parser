# M9 — Actual-image acquisition and bounded line reread

Research only. No production change, LLM inference, model export or real financial actions.

## Protocol

Use the same CORD v2 CC BY 4.0 source and pinned two official training shards as M8. Reconstruct the exact 1,000-row family-component graph (600 earlier rows, 400 M8 source rows), match all three previous M8 selection hashes, exclude its 144 selected components. From the remaining 196 components choose 24 development / 40 held actual OCR observations by a new deterministic hash; 132 still unused for actual OCR. All annotation rows were previously seen for quarantine/label schema, so this is same-source family-disjoint evaluation, not new independent merchants or a fresh source. The seal includes split and normalized-label digests and source hashes. No image, identifier, transcript or model artifact is published.

Re-fit M8's identical sparse linear token-role model on its 80 cached training observations; carry the frozen role thresholds and adjacent-line linkage unchanged. No new label supervision at runtime, no quantities, names or prices generated from arithmetic. Output must copy observed token values. Four OCR hypotheses:

* Baseline `block` (PSM6) and `sparse` (PSM11), unchanged.
* `contrast`: grayscale autocontrast, horizontal ink projection on a reduced image, small rotation search −4°…4° with 12% minimum relative score gain, PSM4 full receipt.
* `reread`: bounded up-to-six row bands proposed from observed PSM4 geometry, excluding detected summary rows and extreme header/footer. Upscale row band up to 3× within 3,200 pixel width, run PSM7 and map boxes back into PSM4 coordinates. Replace only if observable character/numeric/noise heuristic strictly improves; this does not prove correctness. No source annotation coordinates at acquisition.
* Optional confidence-based per-document choice between sparse baseline and alternate full view; score aggregates role confidences with a small item-completeness factor. Choose margin and view using development macro F1 only, break ties by exact tuple F1 and preference for sparse. Since comparison needs both views, this is a selector, not a cost-free pre-acquisition controller. Freeze selector before held OCR; all variants are acquired for ablation, not required runtime cost.

Metrics: same per-document normalized field multiset F1, exact name/line total pair, exact full field tuple, record agreement and one-sided 95% accepted-error bound as M8. Candidate reach is optimistic literal presence from any of the observed candidate views (not multiplicity or correct item association). Paired rescues and regressions compare exact gold-value intersections per receipt with sparse baseline; prediction changes can improve recall but still increase unmatched output. Unlabeled output counted separately. Timing comprises observed OCR/preprocessing durations (not end-to-end latency). Any posthoc best alternative is diagnostic only.

See [source survey](SOURCE-SURVEY.md) for two independent candidate sources and a nonavailable source. No external model/visual transfer or paid inference.

## Results

Dev-selected policy: `contrast:0` (dev macro F1 48.7% versus sparse 40.6%). 40 held family components; held labels: name 100, price 102, qty 81, unit 18.

| Held method | Macro F1 | Name | Qty | Unit | Line total | Full tuple F1 | Exact records |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse | 35.9% | 30.5% | 51.2% | 27.6% | 34.4% | 10.1% | 3/40 |
| block | 36.6% | 22.8% | 56.7% | 30.8% | 36.1% | 10.8% | 1/40 |
| contrast | 38.1% | 32.3% | 50.8% | 29.6% | 39.7% | 15.4% | 3/40 |
| reread | 40.8% | 21.4% | 51.2% | 50.0% | 40.8% | 10.6% | 2/40 |
| contrast:0 | 42.7% | 33.8% | 53.1% | 41.2% | 42.5% | 14.2% | 4/40 |

Literal candidate reach (optimistic existence, not correct item linkage):
* block+sparse: name 47/100, price 59/102, qty 64/81, unit 11/18
* block+sparse+contrast: name 56/100, price 65/102, qty 66/81, unit 14/18
* block+sparse+contrast+reread: name 56/100, price 66/102, qty 67/81, unit 14/18

Acquired 137 bounded row crops, 57 replaced by observable score; 24/40 small-angle deskews; 0 crop failures and 0 failed full views. Selected views: {'contrast': 20, 'sparse': 20}.
Mean measured seconds/view: block 0.732, contrast 0.627, reread 1.016, sparse 0.837. Sparse and contrast selector costs 1.464 s vs sparse 0.837 s; all four diagnostic acquisition costs 3.213 s. Scores exclude role inference and serialization. Reread duration is incremental over contrast.

Frozen policy per-field paired exact gold multiset rescues/regressions: name 7/1, price 10/2, qty 8/3, unit 3/0.

Record gates (acceptance if mean role confidence × completeness meets threshold):
* 0.0: 36 accepted, 32 disagree with gold; 95% upper error 96.1%.
* 0.4: 34 accepted, 30 disagree with gold; 95% upper error 95.9%.
* 0.6: 23 accepted, 22 disagree with gold; 95% upper error 99.8%.
* 0.8: 16 accepted, 15 disagree with gold; 95% upper error 99.7%.
* 0.95: 1 accepted, 0 disagree with gold; 95% upper error 95.0%.

**Conclusion:** the modest actual OCR improvement survives a new same-source held cohort while leaving the prior role learner unchanged. Contrast/deskew and confidence selection account for most extra literal reach; expensive targeted rereading adds only two additional gold-field occurrences to the all-view union. A promising next step is segmentation independent of OCR token detection, multi-view candidate alignment and a learned row-specific acquisition-quality model rather than choosing whole views. Source-diverse matched human/LLM/KIE comparison remains open. No promotion.

## Reproduce

From `research/receipt-heuristics` run `python m9.py <M4-cord-dir> <M7-all-shards-dir> <M8-private-cache> <M9-private-cache> <tessdata-dir>` with bounded single-thread CPU environment. M8 cached train must match the earlier family-selection seal. See M8 for source pins. Caches contain raw OCR and source labels; keep them local. Run `TEST_TESSDATA=<absolute-tessdata-dir> python -m unittest -v test_m9` for six tests including actual engine integration. All previous test scripts and M7/M8 twelve unittest methods passed using their proper individual entry points; a generic unittest discovery calls older script-only tests with invalid argv/cwd, so it is not their supported test command. Core seal, policy, scores, candidate reach, timing and acquisition counts reproduced exactly on cache after acquisition. Correct gold multiset rescue counting and explicit record-gate summaries added without changing prior policy/acquisition.
