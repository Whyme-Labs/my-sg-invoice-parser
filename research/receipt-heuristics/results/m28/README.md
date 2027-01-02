# M28 — WildReceipt image acquisition and contextual role extraction

Research-only diagnostic. No runtime LLM, paid call, real-receipt mutation,
production parser change, training on WildReceipt, or raw receipt export.

## Sources and split

- [Official WildReceipt dataset](https://mmocr.readthedocs.io/en/dev-1.x/user_guides/data_prepare/datasetzoo.html#wildreceipt);
  [SDMGR paper](https://arxiv.org/abs/2103.14470). Official docs mark
  license N/A; underlying receipt rights are unverified. Local read-only
  diagnostic only. Archive SHA-256, original split hashes, and selection
  seal recorded in the runner and aggregate results.
- 1,267 official train images and 472 test images. Test groups joined
  by normalized store name and exact SHA / 128-bit horizontal+vertical
  dHash (Hamming ≤6 and log aspect difference ≤0.08). Entire test
  components joining official train or prior exposed image fingerprints
  (CORD, KORIE, ReceiptQA, ReceiptBench, SROIE) are quarantined. The test
  subset is a deterministic hash-order selection of one record per
  remaining component, not a claim of verified merchant independence:
  430 train records lack a store-name label; visual fingerprints are
  proxies for duplication and may miss altered scans or match lookalikes.
- No store, address, telephone, or payment-card field is a reporting
  target. Source and OCR text remain local and are not emitted in reports.
  The selected target roles are product item, product quantity,
  product price, subtotal, tax, total. All other boxes are negative
  examples, not silently discarded. Multiple gold values per receipt
  remain separate. Box roles are not complete item-row reconstruction.

## Fixed inference variants

1. Baseline: numeric/string pattern and page-position rules.
2. Spatial: row-local label/amount attachment, product-like text and
   numeric co-location, separate cash/change/metadata exclusion.
3. Reconstructed cells (OCR only): group adjacent OCR words by geometry
   before applying the same spatial rules. No gold boxes or text in
   cell reconstruction; role predictions project back to original words.

Reference-box evaluation supplies source text and source boxes to the
same rule heads, never gold class labels. Actual OCR uses local
Tesseract 5.5.0 English, grayscale, bounded upscaling and PSM 4/6.
No reference text or boxes enter OCR or inference. For scoring only,
OCR words map to the gold box covering ≥50% of their area, then
reconstruct the assigned text left to right. A correct actual field
requires exact NFKC/casefold text after whitespace removal (punctuation
and decimal separators retained) plus one agreed predicted target role;
unclassified fragments may still contribute text. Incorrect acquired
text and predicted roles produce FP/FN, unmatched positive OCR output
is FP. Reference-class F1 and actual exact-text-and-role F1 are distinct
metrics. Unlabeled classes are not treated as correct answers.

No source labels were used to fit weights or tune cutoffs. The first
execution used a punctuation-stripping metric and lacked cell regrouping;
its numeric results were not inspected before the stricter metric and
cell ablation were implemented. It is superseded. The final test cohort
was selected before any OCR evaluation.

## Reproduction

Place the pinned archive, prior fingerprint caches (M15), and SROIE
parquet files under a private data root following the runner paths.
Run with local Tesseract English language data, Python, Pillow, PyArrow.
The code creates only private image fingerprint caches and aggregate
metrics; no source images or raw OCR text are saved by the runner.

```sh
python -m unittest -v test_m28
M28_ROOT=/path/to/private-data \
  OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 \
  python m28.py > results.json
```

The source license and prior overlap prevent claiming the 472-image
official benchmark or direct parity with the published SDMGR closed-set
protocol. This is a selected-role, one-record-per-component diagnostic.

## Results

The visual/proxy identity audit is itself material: **322/472** official
test images directly match prior ReceiptBench images under the exact /
near-image rule (361 matching pairs). Component quarantine removes
**341/472** test rows; 129 eligible proxy-independent representatives
remain, including 48 frozen actual-OCR families. The experiment does
not treat duplicated benchmark images as independent improvement.

| Protocol | Baseline macro F1 | Spatial macro F1 | Spatial cells macro F1 |
|---|---:|---:|---:|
| Reference, 129 families | 39.66 | 63.79 | N/A |
| Same 48 reference families | 42.04 | 67.54 | N/A |
| Actual OCR PSM 4, 48 families | 24.32 | 42.94 | 43.85 |
| Actual OCR PSM 6, 48 families | 25.90 | 52.97 | 52.99 |

All 96 OCR calls completed. Exact text acquisition in 700 labeled target
boxes was 388 (55.43%) with PSM 4 and 445 (63.57%) with PSM 6.
Spatial role association has the largest effect; regrouping adjacent
words adds little overall and trades item/quantity accuracy against
subtotal. PSM 6 spatial actual macro-F1 by role:
item 53.10, quantity 64.66, price 64.88, subtotal 42.86, tax 48.15,
total 44.19. This is substantially below the same-family
reference-box spatial 67.54. Neither OCR nor role classification is
solved.

The macro-F1 and risk are diagnostic, not a matched frontier LLM or
full-protocol conventional KIE comparison. No promotion. Next: learn
a compact role/operand association head on verified permitted CORD
training families only; test on the remaining 81 proxy-independent
WildReceipt families with previously unexposed actual OCR (reference
aggregate already exposed). Preserve exact printed evidence, and
audit quantity vs unit/line price annotation differences.

Paired 500-draw component bootstrap intervals (descriptive, percentage
points): reference spatial minus baseline +24.12 [20.17, 27.73];
PSM 6 spatial minus baseline +27.08 [20.90, 32.07]; PSM 6 cells minus
spatial +0.014 [-2.03, 2.06]; PSM 6 cells minus reference spatial
-14.55 [-21.38, -7.42]. The cell-reconstruction effect is not robust.
All original aggregate metrics reproduced exactly in a second 96-call
OCR run; this replay added the predeclared paired bootstrap summary.
11 authored unit tests pass. Aggregate SHA-256:
`5226948490513ffd2749b1168fed9e4c17c5f724f1ce10a7e5de1078c718b2cc`.
