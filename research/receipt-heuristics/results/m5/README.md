# M5 — Unseen synthetic invoice layouts: amount recognition interventions

## Source and frozen split

[FATURA v2](https://zenodo.org/records/10371464), Limam, Dhiaf, Kessentini (2023), Digital Research Center of Sfax; [paper](https://arxiv.org/abs/2311.11856). Author declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original Zenodo archive returned HTTP 403 on this cloud environment. Use the legitimate public [tasiam/FATURA2-invoices mirror](https://huggingface.co/datasets/tasiam/FATURA2-invoices/tree/6dbea252c59b06c0b9fa3f19391e7bac0ab7a482), also tagged CC BY 4.0; exact pin and SHA256 in results.json. No attempt to bypass gated access. Mirror does not expose original class names; see limitations below. 10,000 synthetic invoice images, 50 exact source filename template identities with 200 instances each, no split overlap: 43 mirror train templates and 7 mirror test templates. Numeric ID resets in each split and is not a template key. Filename Template/Instance fields keep all related records together.

M5 trains only M0 structural heads on the same 195 **CORD reference receipts**. No FATURA fit. Freeze 12 mirror-train dev templates (24 images; two per group), 31 remaining mirror-train held templates (one each) plus all seven mirror-test templates (two per group, 14 images) = 45 held images/38 template families. Template groups disjoint from dev; official mirror-test subset reported separately. Exact three sample files per inspected template excluded after initial schema inspection (Template10 and Template12), but template metadata and token shape for those templates was observed; not absolutely blind dataset design. Hash-order selection and label vectors sealed before OCR. No OCR on held until dev policies frozen. This is a new synthetic invoice source; do not confuse with real receipts or compare scores directly to M4.

Tag 1 appears in 8,000 rows/40 templates, matching paper's TOTAL counts and observed monetary-total cue regions; provisional inferred label mapping, not original category name verification. Require one distinct parsed amount within its annotation region; no inferred or summed total, no tag ID at inference. Held has 36 tagged totals and 36 usable total values, 30 labeled families. For tax/subtotal the mirror's coarser tags do not reliably encode original fields. Conservatively accept only explicit cue and single numeric value from a same-box annotated region with no competing label; this is a weak text-derived proxy, not source gold. Held 14 tax proxy values, **zero subtotal values**. No cash/change labels. Subtotal F1=0 in the legacy diagnostic macro reflects missing labels, not zero recognition accuracy. Report total primarily; tax secondary provisional. Do not claim accounting-ready or true financial accuracy.

## Acquisition policies

Primary PSM6 local Tesseract; compare handwritten selection, CORD-trained structural ranking, exact observed currency/grouped punctuation normalizer plus M3 bounded numeric repairs, full sparse PSM11, 2x autocontrast upscale PSM6, and up to two label-anchored line crops reread with PSM7 at 2x (total, subtotal, tax priority). Crop locations come only from primary OCR recognized words and geometry, never annotation coordinates. Candidate values solely from observed OCR strings or bounded source-preserving repairs. No unprinted/derived values. Returned crop coordinates are transformed back to page-relative coordinates; only the actual crop OCR words vote, no duplicated outside crop observations. Dev-selected per-field thresholds and view agreement bonus; adaptive margin trigger chosen with <=1.7 dev calls. Full views collected offline once for fair matched counterfactual evaluation. Independent views/repairs remain fallible, not verified accounting evidence.

| Variant | Total correct /36 | F1 | Reachable /36 | Wrong known totals | Unlabeled total outputs | Calls /45 | Mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Handwritten primary |16|40.0%|22|19|9|45|0.707|
| Structural primary |14|47.5%|22|8|1|45|0.707|
| Extended numeric parsing |14|47.5%|22|8|1|45|0.707|
| Sparse reread |15|51.7%|35|6|1|90|1.442|
| Upscale reread |17|56.7%|36|6|1|90|1.614|
| Targeted crop reread |25|78.1%|31|2|1|93|1.013|
| Adaptive upscale |19|59.4%|30|8|1|72|1.245|

Timings measure OCR and scoring, not decode or full product latency. Both primary modes share actually measured extended computation time; isolated extension overhead not measured. Targeted crop rescues 11 total predictions with zero regressions relative to raw structural and reduces known-label wrong totals 8→2, despite not reaching all possible values. Correct on all labeled instances in 20/30 labeled families vs 9/30 raw. Upscale reaches all 36 targets but only gets 17 correct, revealing ranking/context bottleneck after recognition on this clean synthetic source. Extended numeric parsing alone adds no labeled-value recovery on this cohort. Dev chose adaptive upscale with margin threshold .3; held adaptive does not beat targeted crop. Do not retroactively select it as production winner. Targeted crop total F1 74.3% dev, 78.1% held; 8/12 correct on official mirror-test, with no observed wrong known total in that small subset. Upscale tax proxy 12/14 correct vs 8/14 baseline; crop 8/14, so total-targeted results do not generalize to all fields. No independent financial validation; no promotion. Need new independent real receipts, targeted VAT/tax label evidence and ranker after alternate numerical observation, not unlimited OCR.

## Verify

Python 3.12, Tesseract 5.5.0, English, PyArrow 25, sklearn 1.8.0, Pillow 13.0.0. 36 M5 assertions (137 cumulative) including explicit currency/grouping, invalid numbers, source-conserving joins, no arbitrary joins, crop bounds, labeled/unlabeled distinction, target mutation invariance, call accounting. Actual OCR observations executed once; cached score report replay byte identical. Pairwise diagnostics compute rescues/regressions without exposing source amounts/template IDs. No raw images, words, customer values, models or private cache committed. No production edits, deployment, paid calls or transactions.

Reproduce with authorized local files from pinned mirror train/test parquet renamed train.parquet/test.parquet, plus original CORD pinned files:
```sh
python test_m5.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m5.py /local/fatura /local/cord /local/m5 collect > results-new.json
python m5.py /local/fatura /local/cord /local/m5 replay > replay.json
cmp results-new.json replay.json
python m5_diagnostics.py /local/m5/private-cache.json results-new.json > diagnostics-new.json
```
