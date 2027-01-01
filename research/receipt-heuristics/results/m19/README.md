# M19 — preserve candidate union and expose name-boundary failure

Research only, no production change. No training or raw receipt data exported. The target ReceiptBench collection remains local-only pending complete provenance and rights/privacy review.

## Method
Freeze the scoring program before evaluating the new cohort. Retain every M14 literal candidate and M18 coherent header candidate, add contiguous same-row spans with explicit column-gap and metadata boundaries, and combine bounded rank scores with observed span completeness, business suffix, top position, height and same-position cross-view support. Cross-view support is same-image evidence, not independent validation. No business dictionary or target-source training. Selective score/margin is an uncalibrated diagnostic, not a confidence guarantee. Four unit tests check column separation, literal prefix, candidate preservation and empty input.

Reproduce the M15–M18 sealed cohorts exactly, including M18 SROIE fingerprint cross-screen; all 172 previous selections excluded, including contact-pattern quarantines. From remaining 1,480 components, freeze 56 new (six types, remaining 1,424). Six narrow local OCR contact exclusions leave 50 scored, using same actual OCR two-view acquisition and original merchant-label normalization. No claim every label is exactly visible in the print.

| Method | Exact | Candidate reach | Accepted | Wrong | F1 |
|---|---:|---:|---:|---:|---:|
| M14 primary |3/50|13|47|44|6.19%|
| M18 coherent |3/50|11|47|44|6.19%|
| Union + boundary |5/50|14|47|42|10.31%|
| Uncalibrated selective |4/50|14|31|27|9.88%|

Union 2 rescues / 0 regressions, but 36/50 gold values not reachable and 9/14 reachable still wrongly ranked. Strong abstention/rejection failure, no promotion and no independent proof of gain. The selective threshold is not validated; 27/31 accepted wrong. Candidate pool invariant passed for all scored rows. Exact cached aggregate replay.

## New data directions
- [Turkish Receipt Dataset, SCU-CENG](https://github.com/SCU-CENG/Receipt-Dataset): primary README describes 1,068 mobile receipt images with nine field classes including company name, total and line items, separate 21,315 transcribed crops, stated MIT project license. Verify data-specific rights, privacy, pinned revision, actual image/annotation alignment and train/test family separation before any use. Potential new field-box benchmark rather than another generic English OCR sweep.
- [ExpressExpense SRD](https://expressexpense.com/blog/free-receipt-images-ocr-machine-learning-dataset) explicitly offers 200 images under MIT, but no field labels. [Humans in the Loop](https://humansintheloop.org/resources/datasets/free-receipt-ocr-dataset/) annotated 192 of these with 3,839 boxes (CC0); access form required, no form submission, contact or purchase performed.
- [MIDD paper](https://www.mdpi.com/2306-5729/6/7/78) describes 630 invoices but [Zenodo archive](https://zenodo.org/records/5113009) contains IOB annotations (1.1 MB), not a confirmed image-to-field corpus; four layouts are not broad generalization.
- [Joint multi-modal transformer + rules study](https://www.mdpi.com/2504-4990/7/4/167) describes real receipt annotations but notes identifying details not redacted in the original dataset. Exclude until rights/privacy established.
- [Hyperbots synthetic invoices](https://huggingface.co/datasets/hyperbots-inc/synthetic-invoice-extraction) provide vendor vs buyer roles and varied layouts; synthetic, not actual OCR or real data. Could supplement controlled testing if license confirmed. Do not use an API, create a key, or incur cost.

Next: field-box-aligned OCR and source-specific language/number interpretation on newly verified real public corpus, with held families; avoid more repeated English heuristics on ReceiptBench. The union cannot solve missing name surfaces. No named frontier model or SOTA KIE comparison established.

Reproduce:
`python m19.py <SROIE> <ReceiptBench> <CORD old> <CORD new> <ReceiptQA> <M15 private> <M16 private> <M17 private> <M18 private> <M19 private> <tessdata>` with prior research modules on PYTHONPATH. Only code and aggregate JSON committed.
