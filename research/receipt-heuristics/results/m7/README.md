# M7: actual OCR training, value-level heuristic portfolio and independent transfer

Offline research only, no production/default changes or financial authority. No LLM inference (local Tesseract + scikit-learn). The compact portfolio learns from actual OCR candidate bags rather than only reference annotation text. This experiment **does not establish parity or justify promotion**.

## Evidence contract

- Source: [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98), previously rights-reviewed CC BY 4.0. Unused official train shard 00001, SHA cce4def16a0d6a6c75f80be712f7494c56c318a8829b712f5c62650155c9e58e, 200 rows. All 400 previously exposed rows considered. Connected components of exact geometric text, digit-masked text, or >=0.8 Jaccard line-skeleton similarities (minimum eight unique lines in each) quarantine 18 new rows; 179 surviving provisional template components; use one record/component. Stable hash order precommits 72 actual-OCR training, 24 dev, 36 held. This is a conservative textual proxy, not verified merchant identity nor new independent data source.
- Two OCR views PSM6 and PSM11, same 2400-pixel cap, local English tessdata; no annotations in features. Reference baseline trained on the prior reference-transcription CORD train set; actual OCR train generates 584 value candidates, of which positive total 36, subtotal 24, tax 17. A bag has printed token, geometry join, or bounded OCR-confusion alternative; no accounting-derived amount inserted. Ambiguous repair candidates are not proof of printed content. Raw receipts, private cache, identifiers, model pickle and annotations never published.
- Logistic learns pooled lexical/context/geometry + view-agreement scores; histogram-gradient-boosted tree learns bounded structural/cue primitives. Compare handwritten PSM6, reference structural score, actual-trained linear/tree and 25/50/75% tree blends. All candidates identical for learned methods. Dev independently selects threshold per field and a single overall portfolio by macro F1 before test OCR. Equal 50:50 mix selected. Model serialization sizes (Python pickle in memory only) 238,262 + 435,964 bytes; no model binary committed. No claim of measured portable deployment latency.
- Independent transfer: [ReceiptQA](https://huggingface.co/datasets/mahmoud2019/ReceiptQA/tree/90a07f0f99a266585c601cf5bf938dbc8bc61dc2) 24 newly selected approximate merchant label groups, excluding M6's 48; no ReceiptQA fit, new actual bilingual OCR (ara+eng), semantic cues from M6. Research-only consent and residual identifying text: no external model/visual transfer, no training or raw redistribution. Freeze selection and labels before new OCR. No comparison to published all-QA model scores. Header diagnostic frozen separately from monetary learning. Source manifest/hash in results and M6 SOURCE-SURVEY.

## Results

| Variant | CORD dev macro F1 | CORD held macro F1 | CORD held correct / reachable | ReceiptQA transfer macro F1 |
|---|---:|---:|---:|---:|
| Handwritten | 34.5% | 45.7% | 27/52 | 26.1% |
| Reference-trained structural | 52.1% | 54.7% | 32/52 | 10.8% |
| Actual-OCR linear | 48.6% | 49.3% | 24/52 | 28.3% |
| Actual-OCR tree | 52.5% | 50.9% | 35/52 | 7.6% |
| 25% tree blend (not dev champion) | 51.9% | 55.8% | 33/52 | 30.4% |
| **50% tree blend (dev chosen)** | **52.7%** | **50.9%** | **30/52** | **6.1%** |
| 75% tree blend | 50.9% | 49.8% | 36/52 | 9.1% |

CORD held 74 labeled values (36 total / 23 subtotal / 15 tax); 52 reachable. Selected mix: total 18 correct, 7 wrong, F1 59.0%; subtotal 8 correct, zero wrong, F1 51.6%; tax 4 correct, zero wrong, F1 42.1%. Full labeled and exact vector 11/36; seven records wrong known fields. Total error upper 95% 46.2%; no release. Prior structural scores at fixed .65 outperform all learned variants (60.7% macro); dev thresholds and more training don't automatically improve.

ReceiptQA 53 labeled values (24 total /13 subtotal /16 tax); 38 reachable; selected mix just 4 correct and 16 wrong known (3/24 exact vector). The unchanged M6 .65 fixed-cut consensus replays on the *same* new observations: 28.1% macro F1 and 10 correct (2 true totals); comparative 25% tree blend 30.4% only with CORD-dev thresholds; this is a post-hoc held finding and cannot replace dev champion. Neither sufficient. Prior M6 results on different merchant groups cannot be compared directly. All OCR calls returned valid TSV; summed OCR execution averaged 1.44s CORD held and 5.81s ReceiptQA transfer (two local calls per receipt, excludes ranking).

### Core KIE beyond amounts

Separate direct header answer diagnostic on same 24 new ReceiptQA groups, using unchanged OCR only, no fitting: numeric ordered dates 12 correct of 16 parseable labels (14 accepted; 2 unlabeled, F1 80.0%); receipt number 5/12 correct (9 accepted; 3 wrong known, 1 unlabeled, F1 47.6%); merchant 1/24 exact (5/24 reachable, 23 wrong, 4.2% F1). Normalizations strict: leading zeros preserved, date components order preserved (not inferred calendar order; no full calendar-validity claim), merchant case and punctuation insensitive. Dates and receipt IDs with explicit NA or unparsed format remain unknown and separately counted. This is diagnostic, no evidence of complete KIE or reliable merchant resolution. Item extraction remains open.

## Verification and direction

Reference baseline and enriched cached rerun share identical original metric objects and frozen policy; added deterministic record counts and serialization sizes. Unit tests exercise transitive quarantine, near-duplicate policy, printed candidate bag, target perturbation invariance, evaluation counts, actual TSV integration, leading zeros and header candidate boundaries. M6 fixed-cut baseline replay is independent of new policy (the original .05 agreement rule and .65/.85/.95 cuts).

No promotion: CORD-trained tree overreacts to unfamiliar layouts/Arabic source and candidate ranking is unstable. Next test remaining pinned CORD shards (00002/00003 downloaded and verified; unused 400 images), train stronger **field-specific** controllers on disjoint sources, calibrate on one separate domain rather than selection by source-internal F1, build monotonic evidence/risk checks and merchant/text-line sequence acquisition; reserve unseen ReceiptQA groups only for local research evaluation. No raw source data or model artifacts in public repo.

Run: from research/receipt-heuristics, using verified local dataset paths and local fast eng/ara traineddata:
```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python m7.py CORD_OLD CORD_NEW PRIVATE_CACHE TESSDATA collect RECEIPTQA
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python m7.py CORD_OLD CORD_NEW PRIVATE_CACHE TESSDATA replay RECEIPTQA
python m7_headers.py RECEIPTQA PRIVATE_CACHE
python m7_reference.py CORD_OLD PRIVATE_CACHE
TEST_TESSDATA=TESSDATA python test_m7.py
python test_m7_headers.py
```
