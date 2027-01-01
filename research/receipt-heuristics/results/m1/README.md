# Receipt M1 — SROIE OCR bottleneck and selective second observation
**Research prototype. Historical experiment; the migration adds research files only, not production behavior.** Local receipt total only; no LLM, no cloud OCR, no transaction actions. M0 CORD-v2 features reused unchanged. Results reflect historical scanned Malaysian receipts, not contemporary phone photos or Malaysian/Singaporean invoice coverage.

## Source and preparation
[SROIE 2019 corrected mirror](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/tree/bffe40c26759f3376ec2b3ae9031dbba54cd587c), CC BY 4.0 per mirror, original competition source attribution. Pinned Parquet SHA-256 in sroie.py; 626 train/361 test. [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98) M0 source. No original receipts, merchant IDs, raw text, features or trained weights included in the experiment artifacts; receipts may contain personal data and underlying commercial rights require review. No OCR beyond local Tesseract.

Merchant (normalized source company label), exact normalized text, digit-masked text connected transitively for split hygiene. These are grouping keys, not predictor features. Remove 423 original training rows whose family appears in official test, retain train 164 rows/123 groups and dev 39/34; test 361/153. One receipt per 80 distinct held groups by fixed hash, no total label used for ranking. Normalized merchant names are imperfect; visual near-duplicate and branch brand aliases may remain. Same 80 images used across methods and input views. All have total annotation, exact integer cents.

SROIE reference phrases sometimes contain multiple words, proportionally divide a phrase's horizontal box at whitespace offsets (approximation, not character-level ground truth). Tesseract 5.5.0 English, PSM 6, actual raw image word boxes. One CPU thread, no paid compute; per-image timeout 20s, zero OCR failures. Compare handwritten, learned CORD-transfer (M0), learned SROIE lexical, and learned SROIE structural (geometry, context, arithmetic evidence), dev-selected confidence cutoffs frozen before test. No model receives target, merchant, receipt key, hidden annotation or future information at prediction.

## Actual paired results (80 held family receipts)
| Method | Reference boxes F1 | OCR F1 | OCR correct / accepted |
|---|---:|---:|---:|
| Handwritten | 83.75% | 46.25% | 37/80 |
| CORD structural transfer | 67.14% | 33.60% | 21/45 |
| SROIE lexical | 85.53% | 58.50% | 43/67 |
| SROIE structural | **96.25%** | **58.75%** | **47/80** |

Reference candidate recall 80/80. Actual OCR correct amount present in numeric candidates on 58/80 (72.5%); 22 unrecoverable by ranking alone. SROIE structural identifies 47/58 reachable totals (81.0%). Reference structural 77/80; 3 wrong. OCR structural 33 wrong accepted; not safe for autonomous accounting. CORD transfer notably degrades across countries/layouts, so field-specific adaptation needed. No item, tax, date or merchant extraction metric here; SROIE labels only total, date, supplier, address, not tax or line items.

## Selective extra observation (idea from heuristic-learning-experiments)
Inspired by [active observation](https://github.com/koriyoshi2041/heuristic-learning-experiments/blob/main/extensions/activecache/USAGE.md), not copied code. Before any image OCR, fix trigger: learned score below .80, disagreement with handwritten, or absent candidate; if primary candidate exists choose its row region (±10% height), do one PSM 11 crop reread. Adopt crop candidate only if higher score and explicit total cue. Extra observations on 36/80 images; final 48/80 correct (60.0%), one rescue, zero regressions in correctness; eight predicted value/score changes. This narrow heuristic bought little improvement. It does not measure a new OCR model or prove selective inspection wins. Next: train observation selection on separate dev images, compare fixed whole-image rerun, candidate-led crop, deskew/contrast and multi-view bounded budget. Use independently frozen held receipts. Do not tune these 80 as future test.

Timing: raw OCR median ~0.59s per receipt (p95 ~2.5–3.1s observed), crop median ~0.20s. Runtime token cost zero. End-to-end image OCR remains much slower than candidate ranker.

## Replay
Python 3.12, NumPy, scikit-learn, SciPy, Pillow, PyArrow, system tesseract with English language data. `sh fetch-sroie.sh /path/to/sroie`, and `sh fetch-cord.sh /path/to/cord` (see script; M0 source Parquet files, ~922 MB). `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python sroie.py /path/to/sroie /path/to/cord timing-new.json > results-new.json`. Keep raw files local. Two real 80-image runs reproduced all common metrics exactly; second added adaptive rescue/regression counters (no algorithm change). timing.json and timing-replay.json are separate hardware timing samples. Eight original M0 synthetic checks and ten M1 assertions pass with `python test.py && python test-sroie.py`.
