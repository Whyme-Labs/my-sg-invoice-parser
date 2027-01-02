# M24: Real multilingual OCR recognition, not end-to-end KIE

This milestone isolates recognition on already localized text crops. It is an offline
research diagnostic only: no production parser changes, model training, external
inference calls, network OCR, or language model runtime. The crop archive and label
texts are deliberately not committed. All OCR runs locally on a single CPU-thread
budget. No prompt or output contains raw receipt contents.

## Provenance and evidence limits

* [ReceiptSense paper, v2](https://arxiv.org/html/2406.04493v2) reports that DISCO
  users consented and the release underwent PII redaction and quality review.
* [Publisher's pinned CORU dataset](https://huggingface.co/datasets/abdoelsayed/CORU/tree/b032b74f26346da8c4c090d37079b51adbadcb6d)
  advertises CC BY 4.0 in metadata, but says MIT in the card's license section.
  Both are permissive in principle; this inconsistency and residual privacy risk
  are reasons to retain the data only as a local evaluation diagnostic, not train
  on it or redistribute it. The test ZIP is 38,735,132 bytes and its LFS SHA-256
  matches the pinned source, as recorded in the seal.
* The paper and card round the test set to 4,500; the archive actually has 4,523
  image/transcription pairs. The 3,996 line-suffixed crops, 460 named field crops,
  and 67 unsuffixed images are different tasks; the line and total metrics are
  separately reported.
* Filename-derived provisional parent grouping finds 2,909 groups, but this is not
  a verified family definition. 27 crops across 19 filename roots match exact
  receipt IDs in the previously acquired 524-image ReceiptQA test archive; no
  exact crop/full-image byte hash matches. All identified roots are excluded from
  the sample. The absence of an exact identifier match does not prove independence,
  especially across archives from the same consented capture source.
* Twenty exact image-duplicate groups (42 rows) and 501 narrowly contact-like
  transcriptions are removed (possibly overlapping exclusions). The contact
  screen can remove long receipt numbers too and is not a proof of PII-free data.
  A second screen applies to OCR outputs; any flagged crop is removed from every
  paired comparison. Selection is deliberately conservative, not population
  representative.
* Paper historical CER/WER: Tesseract 15.56/30.78%, specialized OCR 7.83/27.24%,
  and Azura OCR 6.39/25.97%. We do not claim matched comparison: the archived
  count, balanced sample, Tesseract configuration, Unicode/RTL handling and
  normalization protocol are not established to be identical. These historical
  values are not an LLM KIE benchmark.

## Frozen evaluation protocol

The selection is deterministic from a salted filename hash, one crop per
provisional root, 32 line crops per reference language stratum (English,
Arabic, mixed, other/numeral) and 24 labelled-total crops. Reference-derived
strata are used only for balanced evaluation, not fed into any OCR variant.
No threshold or model was tuned on this sample. Each variant uses Tesseract
5.5.0 PSM 7, comparing fast and best language pair/order and single-language
fast models. The stronger model is the official [tessdata_best pin](https://github.com/tesseract-ocr/tessdata_best/tree/62367fe704461011109aafb29855b0ebb74b6f3d).
Fast and best model hashes are verified before use; the Arabic best weights are
also verified by the upstream Git blob hash. Weights are not bundled.

The three predeclared blind portfolio policies select the higher mean TSV token
confidence between language orders, or compare raw and bounded upscaling for
crops shorter than 32 pixels. These are simple, uncalibrated diagnostic
selectors, not proof of safety or production reliability. We report cumulative
per-crop runtime of the actual calls, not just winning latency.

All 4,523 label files decode as JSON arrays of strings (16,369 elements). The reference is the ordered strings joined by spaces, not the literal serialized JSON. Exact text and micro CER, WER use NFC and whitespace collapse; case and
punctuation retained. CER is codepoint Levenshtein distance, WER is whitespace
token edit distance; both are divided by total reference lengths and may exceed
100%. Logical bidi/token order is not silently corrected. Numeric sequence exact
normalizes Unicode decimal digits and Arabic decimal/group separators, preserves
ordered numeric token sequences and counts extra/missing sequences as wrong.
It neither converts currency nor asserts receipt totals. Total-crop results
assume localization is already supplied and are not full receipt extraction.

The paired bootstrap samples within the four reference script strata, one crop
per provisional root; interval estimates are descriptive, not population-level
or genuine verified independent receipt-family uncertainty. The unweighted
balanced sample is not a source prevalence-weighted estimate.

## Invalid first pass and correction

The initial implementation inadvertently treated each JSON-list label as literal text. The anomalous zero exact results prompted a format audit: every file is a JSON string list. The 948-call initial pass was invalid and its results were quarantined, not used for conclusions or variant selection. We fixed decoding, added structural tests, regenerated the sealed sample under the identical seed and fixed eligibility rules (contact screening now sees the true joined label), and reran every OCR variant from scratch. This is a corrected diagnostic, not a previously unseen independent confirmation; the original sample was exposed. No model, selector, threshold, or preprocessing tuning was done based on the invalid scores.

## Reproduce

Use a local copy of the pinned archive and the pinned Tesseract data directories.
Supply the previously collected receipt comparison fingerprint JSON (list of
ID / full-image SHA-256 / perceptual descriptor / aspect ratio; only first two
used). For privacy, no referenced raw dataset, name, OCR output, or fingerprint
list is exported here. The cache contains hashed keys and aggregate score
counts only; it stays local. The release results are aggregates only.

```sh
python -m unittest -v test_m24
python m24.py LOCAL_ROOT FAST_DATA_DIR BEST_DATA_DIR RQ_FINGERPRINTS run
python paired24.py LOCAL_ROOT/scores.jsonl
```

## Next KIE benchmark intake (same source, no training)

The same pinned publisher releases small item-information CSVs (7,000 train,
1,500 validation, 1,500 test) with ten columns including item name, Brand,
Weight, Number of units, Pack and Price. `ie_intake24.py` verifies all three file
hashes and computes a source-only audit. There are no parent receipt IDs. 194
of the test rows (180 distinct normalized names) repeat a name in train or
validation; 86 names have conflicting attribute tuples across splits. Those
rows cannot establish unseen-name generalization without family-level
quarantine.

A literal contiguous normalized token-span availability audit (not a learned
extractor, not proof of correct semantic role) finds Brand visible for
1,146/1,191 nonempty test labels, Weight for 392/970, and Number of units
for 290/1,498. Of the last set, 1,329 labels equal one. This suggests a future
benchmark must distinguish explicit quantity evidence from an assumed default.
Oracle-looking label access is used only for descriptive dataset audit, never
as model input. A brand dictionary plus numeric role grammar and verified
candidate selection would be a sensible next comparison, but only if source
rights/provenance and split contamination are handled. Paper-reported
historical Mistral three-shot performance (80.26 F1) is contextual rather than
matched; original scoring details and inputs need verification.

## Corrected paired results

152 crops sealed, 947 actual OCR calls including 35 height-based extra calls;
no execution failures. The conservative paired output filter removed 22 crops,
leaving 108 line crops and 22 labelled-total crops. The corrected selection digest
is recorded in the result file. The seven fixture groups and aggregate replay,
bootstrap replay, and item-source audit replay all pass.

| Line recognizer | CER ↓ | WER ↓ | Exact lines | Numeric sequences exact (63) | Mean CPU-side elapsed per crop |
|---|---:|---:|---:|---:|---:|
| Fast English only | 61.49% | 81.07% | 21/108 | 26 | 0.226 s |
| Fast Arabic only | 88.73% | 111.83% | 3/108 | 5 | 0.074 s |
| Fast English + Arabic | 58.90% | 80.18% | 20/108 | 25 | 0.283 s |
| Fast Arabic + English | 58.29% | 79.29% | 20/108 | 22 | 0.275 s |
| Best English + Arabic | 55.25% | 76.33% | 26/108 | 24 | 0.394 s |
| Best Arabic + English | 53.59% | 78.11% | 25/108 | 21 | 0.417 s |
| Fast dual-order confidence | 58.84% | 78.99% | 20/108 | 24 | 0.558 s |
| Best dual-order confidence | 54.53% | 78.11% | 25/108 | 22 | 0.811 s |
| Fast height + confidence | 58.23% | 79.59% | 20/108 | 25 | 0.354 s |

Best Arabic-first improved CER by 5.30 percentage points over fast English-first
(descriptive 95% paired interval -9.06 to -1.92 pp), but regressed numeric
sequence exactness 25→21 (three rescues, seven regressions; interval crosses
zero). Best English-first improved exactness 20→26 (seven rescues, one
regression), not Arabic-only or mixed exactness, which both remain zero.
English-only strata CER improved 31.11%→18.52% with best Arabic-first; the
Arabic-only stratum remained 81.86% and mixed 51.76%. Fixed height rereading made
only a 0.66 pp CER improvement, with no exact/numeric change. Confidence
combination did not outperform its better single model and almost doubled
latency. In already localized total crops, numeric exact was 11/22 with fast
English-first, 12/22 best Arabic-first. Complete exact text fell from 1 to 0.
These are poor generalization results, not a release or frontier/KIE parity.

### Retrospective mixed-script output-format check

To distinguish output serialization from actual recognition, 24 already
exposed Arabic/mixed crops were selected by a separate hash. A local rerun of
best Arabic-first TSV reproduces all saved score counts; plain text output
adds 32 Unicode format controls (none in gold). Plain text with those removed
improves CER from 63.62% TSV to 61.23%, WER 88% to 82%, bag word recall
29% to 36%, and exact 0→1. Reversing word order generally worsens CER/WER.
Numeral ordered-sequence exact stays 3/15 with format controls stripped;
six crops are empty. This is an exposed format-sensitivity diagnostic,
not an improved deployable selector. Even order-insensitive recall is low,
so output ordering alone does not account for the acquisition gap.
All 48 additional OCR calls completed, and the aggregate replay is exact.
