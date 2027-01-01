# M11 — Field-level fusion of independently observed OCR hypotheses

Research only; no production/financial action, model export, user images, paid compute or external visual transfer.

## Protocol

Reconstruct exact 1,000-row CORD component partition using pinned source files, verify M8/M9/M10 development and prior-held hashes plus aborted M10 held quarantine, use final 36 never-acquired representatives from M8's 340 eligible components. Prior labels inspected for quarantine only; same source. Earlier M8 80 train cached OCR/geometry supervised linear role model unchanged. Train stacked candidate role rankers on **M8 dev24 + M9 dev24** with existing observations, not role training or earlier held; M10 dev24 calibrates. These are reused prior development observations, not independent validation. Match candidate row to annotated item one-to-one by exact observed name or at least two observed matching numeric fields; weak alignment is not verified row-level gold, skip unmatched. No ReceiptQA or KORIE training.

Each actual OCR view: role tagger yields per-token scores. Propose contiguous literal observed name spans of up to six alphabetic/alphanumeric tokens and all parseable numeric-role hypotheses, including alternatives below argmax. Geometry aligns near normalized row centers, at most one row from each view; aggregate same-value, same-position observations, not distinct equal-valued printed occurrences. Contrast and derived projection/reread are one vote family; do not treat as independent OCR engines. Bounded 12 name/8 numeric role pools, at most four per field and optional missing numeric; one name plus at least one numeric field required, skip groups unanimously summary. Feature-only linear ranker fitted per role on weak aligned labels (no merchant text identity); compare structural confidence+view agreement score. Row geometry, occurrence conflict, evidence-preserving literal transcription required; reject overlap between chosen role observations even across views, never invent a missing number, quantity or name.

Soft arithmetic scoring only when independent printed quantity, unit price and line price all available. Quantity and monetary normalized values scaled by 100; test qty×unit against 100×line total within one cent. Not assume all receipts obey arithmetic (discounts/fees), therefore not a validity rule. Select mode/threshold/bonus only on calibration macro F1, tie by tuple F1, prefer smaller bonus. Predeclare best learned and best heuristic comparator from same calibration grid; no tuning on held. Compare unchanged M8 sparse, M9 and M10 whole-view selection; M10 is primary paired baseline. Fusion challenger remains shadow even if calibration below baseline. Report field multiset and tuple exact F1, record agreement, error/coverage, paired rescue/regression, optimistic candidate union and same-row hypothesis availability. Same-row reach does not prove conflict-free assignment or correct item association.

Independent 16 new ReceiptQA normalized merchant-label groups after all 90 prior groups excluded; first four human item labels name, quantity, price only (unit unknown); strict local evaluation with actual bilingual OCR, no external transfer. Source rights/provenance and contact/data limitations documented in M6/M8 and [source survey](SOURCES.md). Paired family bootstrap; no claim of frontier parity or deployment readiness.

## New dataset intake

Audit actual Mendeley author-published file before claiming independence. [Source survey](SOURCES.md) and aggregate mendeley-audit.json document pervasive CORD overlap and three repeated predictions per test receipt; exclude release from learning and independent evaluation. KORIE whole-image archive obtained through the official public Drive download; 156 image-label pairs, 68 joins to item CSV and 63 exact parent groups unused after M10 crop exclusions. Actual full-image benchmark deferred until semantic class mapping, privacy and family review. This research is intended to establish evidence, not inflate dataset counts.

## Results

Stacked training: 760 row clusters, 74/122 annotated items weakly matched. Role candidate positives/total: name 54/440, qty 45/63, unit 15/32, price 52/134. All four linear role rankers fitted. Calibration M10 baseline 33.3%, best fusion heuristic 32.2% (cut .65, arithmetic bonus .16), lower than baseline. Dev best separate learned comparator cut .35/bonus .16; freeze both before held score. Retain M10 research champion.

### CORD (36 final same-source components)

| Method | Macro F1 | name | qty | unit | price | Full tuple F1 | Exact records |
|---|---:|---:|---:|---:|---:|---:|---:|
| M8 sparse | 24.6% | 27.1% | 26.3% | 19.0% | 25.8% | 4.3% | 0/36 |
| M9 whole view | 38.9% | 30.4% | 47.4% | 41.7% | 36.4% | 8.8% | 2/36 |
| M10 whole view | 39.4% | 31.4% | 47.0% | 41.7% | 37.6% | 8.8% | 2/36 |
| Fused heuristic | 28.8% | 4.4% | 53.3% | 10.5% | 47.1% | 2.2% | 0/36 |
| Fused learned | 31.1% | 22.3% | 50.4% | 8.8% | 42.7% | 11.1% | 0/36 |

Macro delta 95% family bootstrap vs M10: -23.87 to +1.32 pp; tuple delta -15.18 to +0.71 pp. Fused exact gold rescue/regress: name 1/22, price 17/6, qty 12/3, unit 1/5.
Bounded fused pool reach: name 44/91, price 57/92, qty 63/76, unit 14/17; all labeled fields in some same-row cluster 19/92 gold items. This does not prove correct association or conflict-free assignment.
Arithmetic bonus: 0 independently observed triples selected, 0 consistent / 0 inconsistent; removing arithmetic bonus yields identical macro F1. 213 emitted fields have observed view/box evidence; all records disagree with gold among accepted fused records (25/25).

### ReceiptQA (16 new real merchant-label groups)

| Method | Macro F1 | name | qty | price | Full tuple F1 | Exact records |
|---|---:|---:|---:|---:|---:|---:|
| M8 sparse | 23.4% | 11.2% | 30.3% | 28.6% | 4.4% | 0/16 |
| M9 whole view | 26.0% | 10.8% | 40.0% | 27.4% | 6.3% | 0/16 |
| M10 whole view | 25.9% | 10.6% | 40.0% | 27.0% | 6.2% | 0/16 |
| Fused heuristic | 13.4% | 2.0% | 27.9% | 10.1% | 0.0% | 0/16 |
| Fused learned | 10.9% | 0.0% | 23.5% | 9.1% | 0.0% | 0/16 |

Macro delta 95% family bootstrap vs M10: -24.05 to -0.89 pp; tuple delta -15.22 to +0.00 pp. Fused exact gold rescue/regress: name 0/4, price 2/8, qty 2/4.
Bounded fused pool reach: name 19/41, price 31/40, qty 15/15; all labeled fields in some same-row cluster 14/43 gold items. This does not prove correct association or conflict-free assignment.
Arithmetic bonus: 5 independently observed triples selected, 0 consistent / 5 inconsistent; removing arithmetic bonus yields identical macro F1. 274 emitted fields have observed view/box evidence; all records disagree with gold among accepted fused records (16/16).

**Conclusion:** unconstrained field fusion fails. Some CORD quantity/price values are recovered, but item-name coherence and tuple identity regress sharply. Learned weak-alignment ranker also underperforms prior; independent ReceiptQA macro regression interval excludes zero. Soft arithmetic cannot repair recognition/role matching if complete printed triples are absent or wrong. Do not promote. Next restrict numeric fusion to a validated complete name/row anchor; treat item name spans as sequence evidence, learn abstention rather than maximizing field count. Preserve best existing whole-view baseline.

ReceiptQA actual source transfer seal: 41 name/15 quantity/40 price parseable, 23/46/24 explicit unavailable, three quantity unparsed. Mean total acquired-view OCR duration CORD 4.563s, ReceiptQA 10.912s; not end-to-end or optimized latency. 42 ReceiptQA groups remain unused.

The new full-image KORIE intake and Mendeley overlap audit materially improve benchmark validity: next independent Korean whole-image evaluation can use up to 63 exact parent groups after privacy/family and schema screening. Mendeley is not independent of CORD: all 792 nonempty training name signatures match, 451 multi-name matches, 656 exact item tuple signatures match; 30 unique test receipts, 17 name signatures overlap. See aggregate audits.

Reproduce: single-threaded Python m11.py <M4 old> <M7 new> <M8 cache> <M9 cache> <M10 final cache> <M11 private cache> <tessdata> <ReceiptQA folder>. Use script mendeley_audit.py and korie_full_audit.py for source intake. All initial aggregate metrics exactly replayed after adding bootstrap, frozen separate comparators and pooled reach; five unit tests including arithmetic(no invention), conflict, row matching and one-to-one weak labels. All non-research tree entries unchanged.
