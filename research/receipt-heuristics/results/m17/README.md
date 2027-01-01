# M17 — observed cue region OCR and guarded switching
Research-only, no production change, no runtime LLM, no raw images/labels/IDs/model exports or training on ReceiptBench.

## New held source cohorts
Reconstruct M15 and M16 exact source visual-family seals from pinned ReceiptBench archives and private fingerprints. Exclude all 84 past selected components, including privacy exclusions; remaining 1,656, freeze 48 new across seven types (metro eligible exhausted under prior seals), 1,608 remaining. Seven local narrow contact-pattern screens exclude rows, 41 scored. No claim that source-family grouping or narrow screen ensures independent real merchants or all PII removal.

## Acquisition and fixed selection
Use prior actual CORD M7 dev24 with exact source seal and cached block/sparse OCR. No held tuning or ReceiptBench training. For a document, locate explicit total/fare/payable cues in already observed OCR rows. Nonoverlapping maximum two bounded strips; if none found, bottom 37% fallback. Read directly from EXIF-normalized **original image pixels** (not only baseline resized text), contrast normalize, scale up/down within 2x/2400px, PSM6, reproject boxes back to original baseline coordinates. Header diagnostic reads top 34% as a separate region. No annotation-driven crops, no synthetic missing values. Candidate scores only from observed text; cross view max protects against duplicate observation voting. Fixed source dev compares primary M15 total, union, two weak-primary switches and score margin switch; all tie 9/24 correct (37.5% F1), reach13→14. Freeze primary M15 on tie. This deliberately means extra crops not required at runtime for the selected policy; held extra acquisition is research diagnostic only.

## New actual ReceiptBench results
| Field / method | Exact correct | Accepted | F1 |
|---|---:|---:|---:|
| Total fixed primary | 16 | 40 | 39.51% |
| Each alternate total switch / union | 15 | 40 | 37.04% |
| Seller primary | 4 | 39 | 10.00% |
| Seller header crop union | 4 | 41 | 9.76% |

All 41 scored labels present; primary total wrong24, alternate25. Two additional literal target candidates recovered (25→27/41 union reach); rankers rescue **none**, one regression. Paired family bootstrap delta 95% [-7.50,0] pp for all alternates. Seller reach13→17/41, exact4 unchanged, no rescue/regression. Thus simple localized extra OCR increases candidate availability without improving top-ranked output; preserve primary. 103 extra crop calls over 48 selected images, zero failed; mean 1.18s extra vs 1.90s two baseline OCR views. This is measured acquisition time, not a full pipeline runtime. No release or frontier parity. Original total/seller labels not independently verified visually printed; candidate reach still optimistic over whole documents.

Three unit test methods include region bounding/fallback, preserving primary high score and conservative switch. Old M15/M16 seals, CORD dev source selection, fixed policy and exact original aggregate cached replay verified; bootstrap added without altering original metric or selection. Nonresearch tree unchanged.
Next: stop adding generic rereads; diagnose field-specific rank validity using observable anchor-to-value distance, exact printed vs normalized targets, merchant string boundary/line coherence, and provenance. Use additional rights-cleared receipt or invoice sources with **true OCR boxes / merchant/total anchors**, improve role selection under matched actual OCR before evaluating untouched ReceiptBench groups. Seek source-diverse, local no-training target evidence, never label-assisted inference.
Reproduce with prior M16/M15/M14/M11/M10/M9/M8/M7/M6/M5/M4 modules, `python m17.py <ReceiptBench> <CORD old> <CORD new> <ReceiptQA> <KORIE> <M15 private> <M16 private> <M17 private> <tessdata> <M7 private>`. Only aggregate result is released.
