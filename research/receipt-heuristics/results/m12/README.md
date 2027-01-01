# M12 — Korean whole-receipt recognition on independent KORIE source

Research only; no production, paid inference, training on KORIE, raw receipts/text/IDs or model export.

## Source, privacy and label contract

[Author KORIE release](https://github.com/MahmoudSalah/KORIE) data CC BY 4.0, [Kasem et al. paper](https://www.mdpi.com/2227-7390/14/1/187) describes de-identification; actual downloaded detection-test archive SHA-256 9ee798ddaea26a1727eba6956d78154c01fdd00242994ae1110fd7e979fbf66b (156 matching image and YOLO-style files). Item CSV SHA-256 8a4bb592f698a39eb4c6cee534fee27e4b6e4a1d7f78a393cc089e15dc4d7780 joined in M11; explicitly exclude previous M10 OCR-crop 60 parents (5 overlapping full joined parent IDs). 63 eligible groups, 98 item rows, no exact multi-item name roster or near image dHash duplicates under predeclared threshold (<=12 bits of 256 plus aspect ratio tolerance); select 36 stable hash-order components before OCR, 27 remaining. This is parent and approximate template disjoint, not verified merchant disjoint. A label contact-like screen and conservative local whole-image OCR contact/card/identifier regex screening exclude complete receipt if detected, independent of model outcomes; not a comprehensive de-identification review. Never output raw OCR, source IDs, receipt pixels or data. No external transfer or model fitting.

Source schema important: Item_Name is often a compound **row-like string** containing description plus repeated numeric fields; all 98 nonempty labels normalize, 58 have a Hangul-containing comma-delimited leading segment with purely numeric/punctuation suffix. Preserve strict original name label rather than silently rewrite. Report original field multiset F1 and explicitly derived segment-only diagnostic (and alphanumeric compact/Hangul-only normalization diagnostics on replay), which are **not** author official item truth. Quantity/Price/Total Price parsed as explicit numeric values with well-formed commas and decimal fraction at most two digits, fixed 100-scale; no amount inference, no rounding or unit assignment beyond CSV heading. Unparsed nonempty labels counted separately; missing fields treated as unlabeled. Oracle candidate reach from observed OCR is optimistic existence (not association). Author README lists entity schema, but numeric YOLO class-ID ordering not verified; do not use box labels for semantic roles. Generic geometric rectangle coverage is diagnostic only; no class mapping or oracle box-derived KIE. Historical author-reported Qwen/Tesseract metrics use different protocols and inputs, no frontier parity claim.

## Method

Verified local existing Tesseract engine, copied existing eng.traineddata and official Korean language data only from [tesseract-ocr/tessdata_fast pinned commit 88169441a5a6de8aa40939d709b3db1ab4270774](https://github.com/tesseract-ocr/tessdata_fast/tree/88169441a5a6de8aa40939d709b3db1ab4270774) Apache-2.0; hashes in result. No software or dependencies installed. Same actual normalized full-image pixels (max edge 2400) to English versus Korean+English; matched PSM6 and PSM11 separately. Unchanged CORD M8 sparse role model refitted on same cached training and thresholds, plus fixed handwritten Korean structural baseline (literal Hangul row name, observed numeric columns following last Hangul token, quantity/unit only when at least three numeric values, summary terms excluded). No held tuning, no new ranker training. Compare variants as predeclared diagnostic ablations, not selected production policy. Do not invent quantity=1 or price.

Aggregate field multiset and tuple F1, record accuracy/accepted error bound, literal candidate reach, numeric-only macro, paired 1,000-family bootstrap language delta on unchanged sparse role model. Timing acquisition only, no named paid/external model. Prior M10 oracle cropped-region recognition is a separate protocol, not full-image KIE.

## Results

36 preselected full-image components, 8 OCR-pattern quarantine, **28** scored. All four matched view OCR calls completed (zero failures). Output label count 41 complete compound name, 32 derived segments, 39 quantity, 39 unit, 40 line price. Mean sum of two view OCR durations English 4.79s vs Korean+English 9.35s.

| Actual image method | Raw four-field F1 | Numeric-only F1 | Qty | Unit | Line price | Derived name | Hangul-only segment name |
|---|---:|---:|---:|---:|---:|---:|---:|
| eng:block:hand | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| eng:block:m8 | 17.4% | 23.2% | 41.4% | 9.3% | 19.0% | 0.0% | 0.0% |
| eng:sparse:hand | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| eng:sparse:m8 | 12.5% | 16.7% | 34.8% | 5.2% | 10.1% | 0.0% | 0.0% |
| kor+eng:block:hand | 2.5% | 3.3% | 0.0% | 0.0% | 9.9% | 0.0% | 3.1% |
| kor+eng:block:m8 | 14.5% | 19.3% | 34.9% | 8.2% | 14.9% | 0.0% | 9.0% |
| kor+eng:sparse:hand | 1.6% | 2.1% | 0.0% | 3.8% | 2.4% | 0.0% | 2.6% |
| kor+eng:sparse:m8 | 11.3% | 15.1% | 32.2% | 4.7% | 8.3% | 0.0% | 4.0% |

Every variant zero exact item tuples and zero complete records. English-only hand baseline emits nothing because it explicitly requires a Hangul name, not a competitive English baseline. Raw compound-name exact F1 0 everywhere; derived complete leading segment also 0, loose Hangul-only diagnostic up to 9.0% (not official name correctness). CORD-trained role learner does not transfer. Korean+English sparse macro delta 95% bootstrap [-0.05174420592791832, 0.026439292155391963] includes zero.

Optimistic literal numeric reach across both full-image OCR views, same observed candidates/label contract:
* eng: name 0/41, price 33/40, qty 36/39, unit 31/39
* kor+eng: name 0/41, price 36/40, qty 38/39, unit 34/39

Thus numeric recognition is frequently possible (Korean+English 108/118 field occurrences vs English 100/118), but selecting the correct role and matching the right item is the major bottleneck. Language model change alone does **not** improve extraction.

Geometry-only diagnostic (no semantic box-class mapping):
* eng:block: {'rectangles': 1105, 'with_any_word_center': 938}
* eng:sparse: {'rectangles': 1105, 'with_any_word_center': 856}
* kor+eng:block: {'rectangles': 1105, 'with_any_word_center': 962}
* kor+eng:sparse: {'rectangles': 1105, 'with_any_word_center': 668}

Rectangle coverage only means a word center falls in an annotated region, not that it contains the correct printed text.

Next evaluate Korean-specific observed row/column roles and numeric candidate rank using validated label schema, complete description evidence and fixed Korean layout cues; reserve 27 unseen exact-parent candidates, perform local privacy and merchant/template review, keep prior CORD models unchanged. The compound name schema needs an independent author-label interpretation, not silent cleanup. No result comparable with frontier whole-receipt KIE yet.

Reproduce: python m12.py <KORIE-private> <M10-private-final> <M8-private> <local-tessdata> <M12-private>. The first slow evaluation was interrupted after all raw OCR completed and was cached, no held scores inspected or selection retuned. Pure bounded memoization and equivalent geometry-only literal reach calculation accelerated evaluation; final aggregate exactly reproduced from cache. Six unit tests including fast literal reach equivalence, strict currency/quantity parsing, name diagnostic, print-only row and summary exclusion.
