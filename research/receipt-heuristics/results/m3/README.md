# Receipt M3 — Numeric reconstruction and label-aligned rereading

Research-only; no LLM calls, billing calls, tax calculation, financial posting or production changes. [SROIE corrected mirror](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/tree/bffe40c26759f3376ec2b3ae9031dbba54cd587c) pinned in sroie.py. Mirror CC BY 4.0; underlying receipt rights/PII require careful local handling. This is the **last 29 unique SROIE held merchant/template groups**, after excluding all 80 M1 and 44 M2 held groups. Reuse 28 development families and 164 training rows as before; same ranker fitted on source reference boxes. Freeze selection before reading source images, choose score penalty and cross-view agreement bonus on dev only. 29+80+44=153 official held grouping units; do not reuse these as fresh independent test again. Imperfect merchant/template grouping, historical scans (not new phone photography); no broad generalization.

## Experiment

- Raw Tesseract PSM6 (same original ranking).
- Numeric-only reconstruction: vertically aligned, closely adjacent 2–3 tokens forming a printed decimal amount; alternatively replace exactly one look-alike glyph in a decimal token with at least two observed digits. Need printed punctuation; no decimal invention, arithmetic amount creation or cross-column long-gap joins. Cap 32 alternatives per image. Preserve source box/parts and provenance; discard reconstructed candidates' original token components before scoring, subtract dev-selected 0.20 from repair score.
- Full-image contrast4 same M2 alternative vs single-line OCR (PSM7) around strongest visible total label, excluding subtotal/tax/cash/quantity/discount rows; retain primary words outside band, alternate crop candidates originate only from crop OCR boxes. If no usable label, fall back to contrast4. Same exact one extra observation budget when fixed, same PSM6 <0.75 score trigger when selective. Dev-selected 0.05 bonus only for separate OCR pass agreeing with original numeric candidate, not repeated repairs. Both common cutoffs 0 and 0.65, no held threshold tuning.
- Offline benchmark obtains every view once; report simulated policy costs as sum of actual elapsed per-view CPU wall measurements. No unobserved view is used to select action. 24 synthetic assertions; 59 total with earlier tests. Two exact cached metric replays, including copied repository layout. Not a repeated end-to-end OCR run. Private cache remains local, never commit it.

## Held results (29 receipts, each has source total annotation)

| Policy | Correct | Wrong accepted | Abstain | Candidate reachable | OCR calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|
| Reference text same ranker (not OCR) |27|2|0|29|0|n/a|
| Raw PSM6 no cutoff |21|7|1|25|29|0.756|
| Repair join + substitute no cutoff |21|7|1|26|29|0.757|
| Fixed whole, no cutoff |24|4|1|25|58|1.264|
| Fixed label crop/fallback, no cutoff |23|5|1|25|58|0.998|
| Selective whole, no cutoff |22|6|1|25|34|0.839|
| Selective label/fallback, no cutoff |22|6|1|25|34|0.815|
| Raw PSM6 cutoff .65 |20|5|4|25|29|0.756|
| Fixed whole cutoff .65 |22|4|3|25|58|1.264|
| Fixed label/fallback cutoff .65 |21|5|3|25|58|0.998|
| Selective whole cutoff .65 |20|6|3|25|34|0.839|

Adding both repairs to any whole/label policy reaches 26/29, but does not change exact or wrong outputs at the dev-selected penalty. Join alone introduces seven distinct candidate values across 29 receipts, one new correct amount candidate; single glyph substitutions add no new reachable target. Candidate reachability improved by one at almost no cost, but ranker cannot promote it safely. Fixed whole reread recovers three correct totals, no regression in correctness, no extra true candidate values; improvement is better ranking/context from varied OCR rather than recovery of missing amounts. Fixed label yields two rescues and no regressions, with 20 of 29 extra calls actual crop and nine fallbacks; ~21% lower mean time than full reread, one fewer exact. Selective policy saves 24/58 OCR calls (~41%), but recovers one rather than three with more wrong outputs than fixed. No cutoff variant or policy selected for production; high residual wrong rate. All compared policies small diagnostic, not a statistically reliable advantage. 27 reference correct vs 24/29 best observed image policy is paired same sample; not an across-milestone trend.

## Replay

From research/receipt-heuristics:
`OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python m3.py /local/sroie /tmp/m3-local > /tmp/m3-results.json`
`python m3.py /local/sroie /tmp/m3-local replay > /tmp/m3-replay.json`
`python test_m3.py`.

No raw receipts, text, keys, cached values or trained weights in this repo. M4 should obtain actual OCR for multiple fields on a different corpus (e.g. existing Indonesian CORD source with annotated subtotal/tax/change; distinguish new image observation from previously exposed reference split), and evaluate source-diverse rights-cleared data. No further fresh SROIE claim.
