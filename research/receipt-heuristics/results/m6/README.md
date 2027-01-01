# M6 — Real ReceiptQA transfer; multilingual numeric OCR

## Source, consent, and frozen cohort

[ReceiptQA dataset](https://huggingface.co/datasets/mahmoud2019/ReceiptQA/tree/90a07f0f99a266585c601cf5bf938dbc8bc61dc2) and [author paper](https://www.mdpi.com/2227-7390/13/11/1760), Mahmoud Elsayed Mahmoud et al. (2025). Dataset card MIT; paper reports users consented to research use through DiscoApp and identifying material was obscured. A bounded visual inspection still exposed residual identifying text, so the planned manual visual reference was discontinued and temporary rendered copies removed. Keep all original images, labels, OCR words and cache local; no external inference, no reidentification, no production use, no dataset training or redistribution. This is research-only under the consent described in the paper, not a blanket commercial clearance. The source is real (not CORD, SROIE or synthetic FATURA).

Pinned public test files, SHA-256 in results.json, 521 label documents paired with all 521 images; three additional unlabeled images excluded. Human labels only (15,109 questions; 10,425 GPT questions not used). Exact direct human question templates for total, subtotal, and total tax. Normalize explicit EGP/LE/L.E./E£/Arabic currency affixes, printed grouping/asterisks and Arabic-Indic numerals; no conversion or computed amounts. Whole test: 490 parseable total, 339 subtotal, 334 tax. Distinct unparseable/missing labels counted in the seal; missing is not proof an amount is absent on the real image. Card-paid question answer equals total on all 521 records, so **omit** as independent payment evidence. Inspect source labels for consistency rather than blindly using all QA pairs.

Group by normalized human merchant-answer text (missing names excluded; not independently verified identity or near-alias clustering). 148 eligible groups with parseable total; deterministic hash selection one image from each of 48 groups, before OCR. Selected cohort has 48 totals, 26 subtotals, 24 taxes. It is intentionally enriched in answerable total and named merchants, not a representative test-wide coverage estimate. No ReceiptQA fitting or threshold selection; CORD M0-trained structural heads transfer as-is. Keep unused groups for genuinely new receipt observations; don't present M6 tested samples as fresh again. Some visual inspection of two selected images occurred before OCR, no labels or held predictions used in model/threshold design.

## Matched acquisition and baselines

Local Tesseract 5.5.0; English pretrained data already installed, Apache-2.0 [Arabic tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast/tree/88169441a5a6de8aa40939d709b3db1ab4270774) downloaded to scratch only, SHA digests pinned; no installation or paid inference. Correct EXIF orientation, cap long edge 2,400 pixels, shared input. Single PSM6 English handwritten and structural rankers, explicit numeric normalization, English label crop, bilingual ara+eng primary with normalized numerals, semantic Arabic-label cue projection, bilingual sparse PSM11, or up to two bilingual label-line crops. Crop locations depend exclusively on observed OCR words. Candidate repair only observed tokens/geometry (M3 and M5); never derive values from arithmetic. Fixed 0.65 primary score cutoff on all field models, 0.85 and 0.95 ablations; .05 cross-view agreement bonus fixed from M5. Probabilities are not calibrated safety guarantees. Both modes score shared observations once; no claim isolated normalization latency. Re-read allocations run offline on each image for matched comparison.

Important infrastructure failure: first entire attempt produced plain OCR text instead of TSV because custom tessdata dir lacked the tsv config; Tesseract exit success silently yielded zero parsed word boxes. This invalid run was quarantined, **not a performance result**. Fixed using explicit tessedit_create_tsv=1 plus header validation and fail-closed parse, verified real synthetic English and bilingual OCR integration before repeating same frozen cohort. No thresholds or source selection changed from the invalid attempt.

## Actual held results (fixed 0.65 cutoff)

| Variant | Total correct /48 | Total F1 | Total reach /48 | Wrong known total | Subtotal correct /26 | Tax correct /24 | Macro F1 | OCR calls | Mean sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English handwritten |22|46.3%|38|25|14|1|40.1%|48|2.444|
| English structural |17|42.0%|38|16|13|2|38.7%|48|2.444|
| English normalization |16|39.5%|38|17|13|2|38.4%|48|2.444|
| English targeted crop |19|44.7%|38|18|10|2|33.7%|114|2.802|
| Bilingual numeric |11|30.6%|30|13|10|3|33.3%|48|3.573|
| Bilingual semantic cues |11|30.6%|30|13|10|3|33.3%|48|3.573|
| Bilingual sparse reread |21|48.8%|42|17|13|5|44.7%|96|6.906|
| Bilingual crop reread |14|37.3%|32|13|10|3|34.8%|108|4.033|

All variants zero failed calls after TSV correction. Timings measure OCR and candidate scoring, crop preparation included; not application end-to-end. Macro is three field F1s; non-null output on unlabeled field counts against measured precision but is not verified wrong. Exact vector and known-field-only records in JSON (sparse 12/48 and 13/48 respectively). No sample-independent error-rate guarantee.

Bilingual sparse (a predeclared ablation, **not a held-selected production champion**) reaches 42/48 totals, 19/26 subtotals and 17/24 taxes vs English 38/48, 16/26, 9/24. Five total rescues and one regression relative to English structural, plus higher tax reach. But only 21/42 reachable totals selected correctly (including threshold abstentions); CORD structural ranker loses discrimination on new layouts and languages. Bilingual PSM6 alone loses English candidates, Arabic cue mapping adds no final improvement, M5-style crops do not transfer the synthetic gain. At threshold .85 bilingual sparse 13 correct, 5 wrong of 18 accepted totals, one-sided 95% accepted-error upper bound 49.8%; at .95, 4 correct/4 wrong. Not ready for financial use. The next step is stronger layout/field ranking, distinct hypothesis generation and learned controller with new held families, not just extra OCR calls.

## Model-comparison boundary and next KIE tasks

ReceiptQA paper reports historical GPT-4o/Gemini and other VLM results over **all** QA questions, not the same three fields or this selected cohort. Its GPT-4o human-set overall test EM 29.66% does not establish our parity. Per-record author predictions not available in inspected repository. Planned 12-image agent-assisted reference was abandoned because author redaction was incomplete during visual inspection; no reference predictions, no named model execution, no raw files sent to external services. Reference slice metrics retained as preregistered subset only, agent_assisted_reference=null. Need privacy-cleared identical input and scoring protocol for a genuine current frontier head-to-head. Established KIE methods must be compared on same observable OCR inputs (linear/graph/sequence-labeling baselines) or explicitly matched full-image protocols. No pretrained LayoutLM-style runtime available in current environment without further dependency installation, which is not authorized here.

See SOURCE-SURVEY.md for promising independent real and synthetic datasets, license gating, and remaining CORD shards. ReceiptQA has human merchant/date/receipt-number and row-level item name/price/quantity questions; expand next into core header and line-item KIE on unused families, audit duplicate labels, build domain-aware candidate and sequence ranking, measure both cost and exact field recall.

## Reproduction

Python 3.12, Tesseract 5.5.0, sklearn 1.8.0, Pillow 13.0.0, PyArrow 25. Pinned source/data hashes verified. Copy English traineddata and obtain pinned Arabic traineddata in local dataset tessdata/ only; do not commit models. 39 new assertions including actual OCR integration (176 cumulative). Cached aggregate replay byte-identical, actual valid OCR executed once after correction; paired diagnostics aggregate only. The discarded invalid run does not enter results.

```sh
python test_m6.py /local/receiptqa/tessdata
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m6.py /local/receiptqa /local/cord /local/m6 collect > results.json
python m6.py /local/receiptqa /local/cord /local/m6 replay > replay.json
cmp results.json replay.json
python m6_diagnostics.py /local/m6/private-cache.json > diagnostics.json
```
