# Heuristic receipt extraction M0

A CPU-only post-OCR extraction experiment. Input: text words with bounding boxes and page size. Output: receipt total, subtotal, tax, cash paid, and change, with evidence coordinates. No LLM calls, no neural model, no currency inference, no tax calculation or transaction. Every result requires review.

Inspired by [OCR Without Neural Nets](https://arxiv.org/abs/2612.47867), which outperforms Tesseract on 16 of 35 benchmark tasks but Tesseract leads overall. That paper concerns **image-to-text**; this prototype concerns **text-and-layout-to-fields**. It does not yet ingest a camera image or implement the paper's OCR. It can consume Apple Vision, Tesseract or a separate non-neural OCR engine after integration.

## Quick start

```sh
python predict.py sample.json
```

The handwritten mode uses Python standard library only. Input JSON format is in sample.json (fictional Malaysian receipt, not a proof of local accuracy). Coordinates are axis-aligned. For learned mode:

```sh
# Python 3.12, pyarrow 25.0.1, sklearn 1.8.0, numpy 2.3.5, scipy 1.17.0
sh fetch-cord.sh ./data
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python benchmark.py ./data > ./recomputed.json
cmp results/m0/results.json recomputed.json
python predict.py sample.json --data ./data
python test.py
```

Dataset download is ~922 MB because the original files embed images; only the annotation column is read. All training happens locally. No raw receipts, data, model weights, or source transcripts included in this package. The learned mode fits heads at startup; it is not an optimized production runtime. Amount outputs are numeric values in the printed units, not inferred currency or converted amounts.

## Source and experiment

[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98), author-published Indonesian receipt dataset ([source and CC BY 4.0 license](https://github.com/clovaai/cord)). This pilot uses first official train shard (200) + official validation (100) + official test (100), pinned checksums. 14 documents quarantined for exact full transcribed text or digit-masked full text template overlaps across splits, leaving 195/96/95. Not a merchant-disjoint or near-template audit. Store info and payment metadata are redacted/restricted per dataset documentation; no attempt made to recover it or infer merchants. Valid_line provides annotated transcription/boxes, not complete raw OCR; geometry reassembled from individual boxes, with category/row/group/is_key/gold fields discarded before feature construction. Source labels absent or unparsable counted as no gold value, which can include incomplete annotation. Train on normalized monetary value matching (not exact entity attribution), select thresholds on validation F1 only. No test tuning.

Comparison: handcrafted key rules, lexical logistic regression, and structural logistic regression with relative position, amount rank, neighboring rows, and simple arithmetic consistency cues. CPU-only classical ML; no neural weights. Arithmetic cues are weak evidence, not permission to invent or compute unprinted values.

| Field (gold present) | Handwritten F1 | Lexical F1 | Structural F1 |
|---|---:|---:|---:|
| Total (88) | 85.25% | 82.21% | 94.51% |
| Subtotal (61) | 87.27% | 88.52% | 87.50% |
| Tax amount (38) | 57.14% | 84.93% | 90.41% |
| Cash (60) | 85.22% | 89.66% | 88.50% |
| Change (52) | 77.78% | 84.00% | 95.33% |

Structural total: 86 correct, 8 wrong, 1 abstention over 95 test receipts (88 annotated total values, 7 absent or unparsable). Correct 86/88 present; precision 86/94 = 91.49%. False output includes values on missing gold fields, not necessarily proven misreads. Handwritten total: 78 correct, 17 wrong. Structural tax 33 correct of 38 annotated; change 51 of 52. Structural not universally better (cash/subtotal). Exact binary value matches only; receipt-level complete record accuracy not measured. One-sided 95% error upper bound for accepted structural totals 14.83%, not suitable for silent financial posting. Eight synthetic checks and byte-identical benchmark rerun. Printed values assumed comma/dot grouping or two-digit decimal; uncommon number formats abstain. Mobile latency/memory unmeasured.

## Next

Add OCR from images; compare engine CER/WER and end-to-end field accuracy separately. SROIE has Malaysian receipts (check dataset terms before training); gather consented realistic MY/SG English/Malay/Chinese thermal slips, photos, faded print, folded receipts, negative refunds, SST/GST, zero-rated vs excluded tax, duplicate subtotals, and item-level labels. Keep merchant/template groups disjoint. Test coherent line-items, subtotal/tax/discount/rounding reconciliation, and calibrated 'needs review' before integration with the existing MY/SG Invoice & Receipt Parser. No silent posting or automatic financial actions. The goal is explainable compact local extraction with safe abstention, not general intelligence.
