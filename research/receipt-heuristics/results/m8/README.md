# M8 — line-item extraction from actual OCR and compact token-role learning

Research only, **no production promotion or financial authority**. User requested independent key-information extraction beyond totals. Four top-level item fields: name, quantity, printed unit price, printed line total. No merchant or store-location training labels in CORD (publisher removed store/payment info categories); do not reconstruct absent values.

## Source, privacy and sampling

[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98), CC BY4.0, [publisher specification](https://github.com/clovaai/cord) defines menu.nm, menu.cnt, menu.unitprice and menu.price. Use 400 unused images from official train shards 00002/00003 (SHA pinned in results). Compare all 600 previously exposed rows (400 M0–M4 and 200 M7), exact/digit-mask and >=.8 near line-skeleton union components; quarantine 47 new rows, 340 surviving provisional components. One row per component, precommitted 80 train/24 dev/40 held. Same source with unseen image/component observations, not independent merchants or new source. No annotation categories/group IDs in runtime features. The M8 source schema excludes nested submenu entries, discounts, voided menu, and label arrays/incompletely parsed fields. Unknowns remain unknown.

Local English PSM6/PSM11 actual OCR, 2400 max edge, verified tessdata hashes and valid TSV. Train on overlap alignment of observed OCR word boxes with normalized source annotation boxes, skip ambiguous/unmatched tokens and supervision if aspect-ratio mismatch >0.08 log ratio. 6,767 actual token observations, 3,942 ambiguous/unmatched skipped; 2,825 aligned: 803 name/190 qty/83 unit price/385 line price/1,364 other. Zero train aspect mismatch; no source text or model pickle exported. This is geometry-supervised token tagging rather than only reference-transcription training. 80 train receipts have 209 parsed item records. Feature inputs are OCR words/boxes, positions, neighboring lexical/context and numeric columns, never label positions or categories. Compact multinomial logistic (210,606 serialized bytes locally) and bounded structural gradient tree (889,748 bytes), plus probability mixture; no neural model runtime, no paid compute.

Use each role's literal observed token candidates to group line items; optionally merge adjacent numeric-only row into preceding named row only if fields don't conflict. Preserve observed word text and order, heuristic Arabic reading direction when applicable; no inferred quantity of 1, no computed line price or invented name. Item requires observed name and at least one numeric attribute. Dev grid chooses view, model, shared threshold, and optional linkage. Then role-specific thresholds searched on dev only (name .35, qty .65, unit .45, price .65) using dev macro F1. Final selection frozen before held OCR. No retuning from test.

## Held CORD, actual versus reference transcription

| Method | Actual macro F1 | Name | Qty | Unit price | Line total | Full item tuple F1 |
|---|---:|---:|---:|---:|---:|---:|
| Handwritten item row | 23.9% | 17.0% | 30.2% | 16.7% | 31.9% | 8.5% |
| Linear, dev shared-cut champion | 32.0% | 30.3% | 43.8% | 15.8% | 38.0% | 17.9% |
| Tree, dev selected | 30.8% | 29.4% | 39.6% | 16.2% | 38.0% | 18.2% |
| 50:50 blend, dev selected | 31.6% | 29.4% | 42.7% | 16.2% | 38.0% | 18.2% |
| Field-specific, preferred on dev | 31.5% | 30.7% | 42.7% | 15.8% | 36.6% | 19.0% |

40 held receipts, 98 name/98 line-price/80 qty/30 unit labels; exact normalized field **multiset** matches per document (not independent value positions), plus exact name+line total pair and full tuple multiset. Shared linear 17 correct name+price pairs vs 9 handwritten; field-specific same 17 pairs, 13 exact full tuples, fewer predictions. Exact records: handwritten 0/40, linear and field-specific 3/40. Field-specific 20 records emitted, 17 differ from gold vector; .95 shared rule yields 0 exact accepted records (8 proposals). No release. Unknown output on entire field-unlabeled record separately counted; further unmatched values within labeled records may still reflect missing annotations, not all proven wrong.

**Major diagnostic:** unchanged learned role-specific extractor on the source's curated transcription and geometry, instead of actual OCR, scores **87.7% macro field F1** and 69.7% exact item-tuple F1, 22/40 exact records (linear shared 87.0%; mixture 88.8% macro posthoc). Reference name 82.6%, quantity 95.5%, unit price 76.4%, line total 96.4%. This is a research diagnostic with curated text/boxes, not a true image-to-structured-field result or frontier model. On actual OCR, two-view raw-value upper reach is name 39/98, qty44/80, unit11/30, price43/98; optimistic presence bound not multiplicity or correct item linkage. This indicates fundamental OCR/acquisition and alignment bottleneck prior to ranking. On geometry-aligned held token subset only, block mix token-role F1 name91.8%, qty85.3%, unit85.7%, price88.9%; only 530/1140 block tokens aligned (sparse585/1320). This is biased aligned subset, not full KIE. Actual acquisition mean sum of two view OCR durations 1.38s/held CORD; no failed calls. Only one view used in dev-selected inference, two acquired for evaluation.

## Independent ReceiptQA transfer (18 new groups)

[ReceiptQA](https://huggingface.co/datasets/mahmoud2019/ReceiptQA/tree/90a07f0f99a266585c601cf5bf938dbc8bc61dc2), prior M6 author paper research consent only, residual identifying material observed despite anonymization claim. Strictly local aggregate research, no training, raw distribution, visual/model transfer. Exclude 48 M6 and 24 M7 merchant-label groups, select 18 of remaining eligible with stable hash before OCR. Evaluate first four explicitly numbered item name, quantity, total-price answers, no unit price label; one label per question, unavailable separated. No generated or derived sums. Source JSON item-price labels are numeric floats rather than strings. Initial parser rejected all numeric values; audited aggregate type counts, corrected strictly finite cent-exact label conversion without changing OCR, candidate logic, training, cohort or frozen policy. Original invalid transfer scores discarded. 39 numeric item-price labels, 36 exact-cent parseable and three rejected rather than rounded; 33 explicitly unavailable. Name41 valid/31 unavailable, qty24 parseable/43 unavailable/5 unparsed. Corrected CORD held metrics and policy unchanged exactly.

| Same frozen CORD variant | Name F1 | Qty F1 | Line total F1 | Macro F1 | Exact tuple F1 |
|---|---:|---:|---:|---:|---:|
| Handwritten | 7.1% | 15.4% | 13.0% | 11.8% | 3.5% |
| Linear shared | 9.6% | 25.5% | 18.7% | 17.9% | 7.7% |
| Field-specific | 9.9% | 26.9% | 16.9% | 17.9% | 5.9% |
| Mix | 9.8% | 29.2% | 18.4% | 19.1% | 7.8% |
| Tree (posthoc) | 11.8% | 29.3% | 17.5% | 19.5% | 9.8% |

Field-specific exact names5 of41, qty7 of24, price6 of36; all18 records differ from gold vector. Two-view candidate reach 18/41 names, 23/24 qty, 26/36 prices. There is no basis to claim parity or select tree from held results. Bilingual actual OCR mean sum two views 7.98s, no failed call. Label consent and source privacy forbid actual external LLM comparison. All fields user requested still far from deployment.

## Verification and next objective

Five unit test methods cover numeric label type vs actual OCR parser distinction, geometry ambiguity, structured candidate extraction and no price inference, role-specific gate, actual local TSV. Source selections and label seals; exact cached aggregate replay, all CORD metric objects unchanged through correction. No raw records, filenames, cache, source OCR, original images or trained model artifacts added to public repo.

Next priority is **improve image acquisition and row segmentation** (reference transcription 87.7% vs actual 31.5%); target line crops, adaptive reorientation, multi-scale re-OCR driven by observed row/column cues; learn field-aware view and row selectors from prior training/dev only and test on new remaining components. Warm evidence loop: identify incorrect/absent OCR word candidate vs role error vs association error instead of re-tuning a universal classifier. Preserve prior acquisition channels and compare paired rescues/regressions, actual OCR-only source transfer, conservative accepted-error gate, no promotion without verified independent frontier/KIE comparison. Fresh ReceiptQA merchant label groups remaining 58 (148 minus 48/24/18); no reuse as fresh. All CORD official shards inspected label geometry for family quarantine, remaining eligible 196 unused components from shards 00002/00003 (plus unsampled M7 candidates) may provide new actual OCR observations only, not new source/verified merchant IDs.

Reproduce in research/receipt-heuristics with verified local files and private cache:
```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python m8.py CORD_OLD CORD_NEW PRIVATE_CACHE TESSDATA RECEIPTQA
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python m8_diagnostics.py PRIVATE_CACHE
TEST_TESSDATA=TESSDATA python test_m8.py
```
