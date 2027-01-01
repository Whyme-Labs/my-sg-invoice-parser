# M10 — Ink-band segmentation independent of OCR localization

Research-only. No production changes, no paid inference or raw/model artifacts in repository.

## Protocol

Same CC BY4.0 CORD source used in M8/M9, reconstruct all exact/digitmask/near-skeleton components and confirm previous split SHA digests. From 132 remaining provisional family representatives, preassign 24 development and 36 held. An initial geometry implementation failed its synthetic short-receipt integration tests after development and during acquisition of the original held set; component-height limit scaled too aggressively with page height. Abort the run before held score or complete cache (only progress counter observed), quarantine **all 36 originally assigned held components**, fix the component height ceiling from max(10,min(h×.035,w×.10)) to max(10,min(h×.07,w×.08)) using the synthetic regression, and verify both pure-image and actual OCR short-receipt tests succeed. Reuse development only, assign next 36 deterministically from untouched components, verify exact aborted held assignment digest matches prior seal. Thus 24 development / 36 quarantined / 36 final held / 36 remaining unused. Same-source family-disjoint actual-image observations, not fresh source/merchants. All source labels had previously been inspected for family screening. No held metrics used in tuning.

Reference comparator is **unchanged M9 dev-selected sparse/contrast confidence selector**, with M8 role-specific linear model refit on the identical M8 80 training observations and prior role cuts. No new model fit on held or development. Acquisition:

1. M9 sparse/block OCR and grayscale contrast/small-angle deskewed PSM4 remain unchanged.
2. Pure image segmentation creates connected ink components on grayscale local-background thresholded, bounded downsample. Reject oversized/undersized/thin/noisy components; aggregate horizontal projection and group viable glyph bands; pad and clip overlaps. Proposals require no OCR text or label geometry. Prioritize poorly covered bands using observed contrast word counts/glyph estimates and inner-page location; select up to 8.
3. Upscale padded bands, OCR PSM7, map local word boxes back to deskewed coordinates; reject invalid boxes. Replace band only when observable row letter/numeric/noise score improves. A separate fusion copy may add complementary nonoverlapping observed tokens; conflicts not averaged or fabricated. Do not impute missing price/quantity or use arithmetic-derived fields.
4. Fixed views and margin-based confidence fallbacks against frozen M9; select once on fresh development macro-F1, then exact tuple F1, baseline preference. If new candidate fails to beat M9 on development, prior can remain. Freeze before new held acquisition. Timings include actual OCR/segmentation/crop calls; all views acquired for diagnosis, selector needs both views, no cost-free early-stop claim.

Metrics as M8/M9: per-document field multiset macro F1, full tuples and record agreement; optimistic literal candidate reach, paired exact gold-value multiset rescues/regressions vs M9, receipt-family bootstrap interval (1,000 repetitions) for paired macro-F1 delta. Print-only evidence, unmatched on unlabeled fields separate. No release from aggregate alone; record-wise accepted-error bound and coverage not comparable with named frontier model.

## Independent KORIE reconnaissance

See [source survey](SOURCES.md) for verified actual author-linked CSV and OCR test payloads, rights/provenance, file hashes, privacy limits, full-image archive 256 MiB connector cap. Fixed numeric crop diagnostic with 60 distinct source parent groups, not whole-receipt KIE, strictly local label evaluation. No raw materials exported or used for training.

## Results

Development M9 30.9%, selected projection:0 33.3%. 36 new held components.

| Held variant | Macro F1 | Name | Qty | Unit | Line total | Full tuple F1 | Exact records |
|---|---:|---:|---:|---:|---:|---:|---:|
| m9 | 37.7% | 39.3% | 51.0% | 28.6% | 32.0% | 12.7% | 3/36 |
| projection | 37.8% | 30.4% | 56.8% | 27.8% | 36.2% | 10.5% | 0/36 |
| fusion | 37.7% | 30.2% | 56.8% | 27.8% | 36.0% | 10.5% | 0/36 |
| projection:0 | 39.5% | 36.5% | 56.6% | 28.6% | 36.4% | 14.4% | 1/36 |

Paired delta 1.77 pp, receipt-family bootstrap 95% interval -0.59 to +4.33 pp; includes zero. Exact records regress from 3 to 1. 28/29 emitted records disagree with gold. No release.

Literal gold candidate reach across observation views (not multiplicity or linkage):
* block+sparse+contrast: name 55/95, price 62/94, qty 74/92, unit 17/24
* block+sparse+contrast+projection: name 56/95, price 63/94, qty 78/92, unit 17/24
* block+sparse+contrast+projection+fusion: name 56/95, price 63/94, qty 78/92, unit 17/24

148 bands proposed, 107 crops executed (97 had no PSM4 contrast word center in crop, not necessarily missing from all earlier views), 92 nonempty, 72 replacements, 16 complementary tokens; no crop/full view failures. Fusion yields no additional gold literal reach over projection. Per-field paired rescue/regress name 0/1, price 4/0, qty 6/0, unit 0/0.

Selected 8/36 projection, 28/36 unchanged M9. Mean observed seconds: block 0.701, contrast 0.626, fusion 0.000, projection 1.048, sparse 0.728. Projection costs incremental 1.048s beyond contrast, fusion work is included in this loop. Prior M9 selector acquisition 1.354s, new selector needs 2.402s; all diagnostic acquisition 3.104s, excluding model scoring. Image segmentation itself ~0.102s/receipt.

## KORIE independent numeric OCR crops

| Category (20 distinct parent groups each) | Raw exact | Scale/contrast exact | Either view exact | Rescues / regressions |
|---|---:|---:|---:|---:|
| Item_Quantity_Item_Weight | 8/20 | 10/20 | 13/20 | 5/3 |
| Item_Total_Price | 1/20 | 4/20 | 4/20 | 3/0 |
| Item_Unit_Price | 5/20 | 8/20 | 9/20 | 4/1 |
| all | 14/60 | 22/60 | 26/60 | 12/4 |

Raw 14/60 (23.3%), scaled 22/60 (36.7%), either 26/60 (43.3%). Paired 12 rescues/4 regressions, zero failed OCR calls; average raw 0.250s, scaled 0.241s. Crop region already labeled by the corpus; not full receipt segmentation/KIE. Despite short normalized numeric labels and correct crop supplied, OCR remains a bottleneck on a geographically independent source. No ranking or learner fit on KORIE. Author test full-image archive not retrieved; see source survey.

Reproduce: python m10.py <old-CORD> <new-CORD> <M8-cache> <M9-cache> <M10-private-cache> <tessdata>; python korie_crop.py <KORIE-private-dir> <M10-private-cache> <tessdata>; local single-threaded environment. Both results exact cached replay. Five M10 tests including actual short-receipt OCR, independent bands and conflict-resistant fusion; prior scripts and tests checked separately.

Next: field-wise hypothesis ranking and typed observed arithmetic consistency across a single item row, with geometry-based matching rather than wholesale row replacement. Keep independent segmentation a candidate route, not default takeover. Advance source-diverse whole-receipt testing on remaining 58 ReceiptQA groups (research-only) and the final 36 unused CORD components. KORIE numeric crop recognition needs stronger local text recognition; investigate public author full-image download only through authorized routes.
