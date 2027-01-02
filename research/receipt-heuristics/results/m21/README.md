# M21 — blind physical evidence localization and bounded original-pixel crop

Research only; no production changes, no dataset training, no raw documents/text/labels/fingerprints/model files exported. Same [SCU-CENG Turkish receipt source](https://github.com/SCU-CENG/Receipt-Dataset/tree/f88a3cbf8c04be5e86460b7f19c5e11fa14df305) as M20, source license credits Matterport and underlying receipt rights/privacy remain unverified. This is a new cohort on the same newly tested corpus, not a new independent source.

## Fresh selection
Rebuild exact M20 metadata eligibility and selection seal. Exclude all 48 earlier selected receipts (including duplicates and privacy exclusions). From 139 remaining metadata-eligible test entries freeze 44 by hash before reading target or image evidence, seal f0ae265bce259a6cf7a520c53c22316d4b9aa4dde4f1a6852aba20b945ebd495 (95 remaining before further filtering). Verify every pinned image/label byte against Git blob+size. Compare old fingerprints and seller labels (including all earlier 48), zero visual matches, 18 seller-label matches (conservative exclusion, not proof duplicates). Within selected 39 family components, quarantine 18 rows by prior matches, one representative per eligible component, five further narrow OCR contact-pattern quarantines, 21 scored. No full source-family or privacy validation. Matched test dimensions and label field presence, all 21 totals parseable.

## Fixed blind localizer
Two actual Turkish OCR views, same M20 Tesseract local language data/exact cents. For company: one observed header line based on early geometry, text prominence, suffix/metadata cues; one independent pixel header row derived by downscale, local contrast, character-shaped connected components and row grouping, not a gold box. For total: at most two observed cue/right aligned value regions or amount candidate regions. Reread that proposed region at original pixel resolution (bounded by max image dimension), no gold coordinates used until scoring. Never infer missing amount. Full M20 rank retained; compare crop-only and conservative union where a crop can fill missing full prediction or two independent proposal crops agree. They are the same physical image, not independent truth.

| Field | Any IoU≥0.25 | Any IoU≥0.50 | ≥80% gold coverage and area≤4× gold | Mean best IoU |
|---|---:|---:|---:|---:|
| Company |14/21|8/21|13/21|.400|
| Total |7/21|5/21|7/21|.201|

First company region IoU≥.50 only 3/21. Pixel-specific header 6/21 vs OCR header 3/21; bounded 80% coverage 9/21 vs 5/21; raw crop exact 1 each, only one correct when covered for each proposal source. Important causal separation: even reasonably localized blind crop rarely produced the right complete merchant text. Total cue 4/13 IoU≥.50, fallback amount 1/16; raw crop exact 2/13 and 3/16 respectively. A larger crop is not equivalent to accurate field localization.

| Actual field | Full baseline | Blind crop | Conservative union |
|---|---:|---:|---:|
| Company exact |3/21|1/21|3/21|
| Company F1 |14.29%|4.88%|14.29%|
| Total exact |7/21|4/21|7/21|
| Total F1 |40.00%|27.59%|40.00%|

Union company reach 4→5/21, no rescues/regressions in selected result; wrong 18/21. Total union reach 9/21 unchanged, wrong 7/14 accepted, crop one rescue/four regressions. Extra 71 crops/21 scored (all succeeded), 0.70s mean extra over 2.32s mean base two-view OCR; no production improvement or calibrated gate. Four controlled tests and byte-identical replay. Prior M20 annotated box crop diagnostic is on separate prior-exposed cohort, not an estimate of deployed accuracy.

## Next
Generic line crops insufficient. Prioritize geometric perspective/orientation normalization of the *whole paper* plus text extraction under original-pixel resolution, rather than ever more candidate rankers or crop variants. Test one bounded rectification program independent of labels and measure actual OCR/field reach on a new cohort, or acquire new rights-cleared documents if available. Preserve original coordinates through transform and compare exact source evidence. Remaining 95 eligible metadata rows before future family/privacy screen; exclude all 92 previous selections including quarantines. No target-source training and no claim of frontier parity.

Reproduce with prior research PYTHONPATH:
`python intake21.py <Turkish M20 private> <M21 private>`
`python m21.py <Turkish M20 private> <M21 private> <M15 private>`
`python test_m21.py`.
