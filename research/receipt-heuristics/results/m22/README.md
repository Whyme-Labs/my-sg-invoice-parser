# M22 — whole receipt rectification, source coordinate map and original-image ablation

Research only, no training/export/production changes. Same [SCU-CENG Turkish source](https://github.com/SCU-CENG/Receipt-Dataset/tree/f88a3cbf8c04be5e86460b7f19c5e11fa14df305); field-detection MIT file credits Matterport, not source authors. Underlying receipt rights and privacy unverified; bounded local diagnostics only. No external model calls or package installs.

## New held sample
Rebuild M20 and M21 exact sealed cohorts, exclude all 92 selections including duplicates and narrow privacy exclusions. From 95 remaining metadata eligible (single company and total boxes, bounded size, no exact train image), freeze 48 new, remaining 47. Hash 99b328029e2dabf3a8eba116bb9849b1f65a26a96102e3d3260a5bc321d8c5d3. Verify actual Git byte blob and label, cross-image fingerprints and exact seller labels against prior sources and all 92 earlier samples. 38 within-sample components; 16 prior seller-label matches and zero visual matches, 16 rows conservatively quarantined, one representative per remaining group, eight additional narrow local OCR-pattern exclusions, 19 scored. All totals parseable. These are not comprehensive source-family overlap/privacy checks.

## Blind paper transform and evidence
A bounded grayscale/bright component, robust edge-line fits and validated four distinct corners propose an explicit perspective transform only if paper boundary is well inside image, meaningful tilt/trapezoid and plausible aspect. Otherwise identity. Deskew via local contrast ink component projection score over coarse and fine ±12°; require ≥7.5% gain and ≥1° tilt. Low-luminance-range normalization only. All geometry uses only observed pixels before labels. Explicit output-to-source homography retained; mapped word envelopes checked against source field boxes after prediction, not used as runtime gold. Rotation uses complete bounding extent, no clipping. Output bounded, capped 2400 px matching base preprocessing. Compare same Turkish PSM6/11, fixed M20 locale and M19 company rank; unchanged images reuse existing OCR. No new crop or ranker.

Five of 19 images changed (2 perspective, 2 deskew, 3 contrast, overlapping transforms). 12 paper boundaries clipped, two near rectangular, two low contrast, one component area reject, two accepted. 17 deskew weak. Paper detection deliberately abstains rather than cutting printed text. Five synthetic geometry/provenance fixtures, including +7° visual skew and exact inverse homography.

| Field | Base exact/F1 | Rectified exact/F1 | Union preserve exact/F1 |
|---|---:|---:|---:|
| Company |1/19 / 5.71%|1/19 / 5.71%|1/19 / 5.56%|
| Total |6/19 / 37.50%|5/19 / 31.25%|6/19 / 36.36%|

No rescues, one total regression, one lost candidate each field. Base company reach3/19, rectified2; base total9/19, rectified8. Preserve union emits one additional wrong value each field. Reprojected source-field-box OCR candidate recognition any view company3→2, total5→5; this is oracle localization after OCR, not deployable accuracy. All 38 base calls and 10 extra calls succeeded. Mean base 2.17s, only five changed documents incur 1.60s extra each. No promotion.

## Retrospective source original image vs field image (same M22 data)
The source tree has separate Original Image and Receipt Field Dataset photos. Verified corresponding stem and each original Git blob and size; all 19 differ in encoded bytes, total download 21.0 MB; original-to-field geometric correspondence not independently verified. One original OCR privacy-pattern exclusion leaves 18 scored, all same document targets. No new held claim, no original annotation transfer. Apply same frozen programs.

| Field | Field image base | Original image base | Original rectified |
|---|---:|---:|---:|
| Company exact/F1 |1/18 / 6.06%|1/18 / 5.71%|1/18 / 5.71%|
| Total exact/F1 |6/18 / 40%|2/18 / 14.81%|2/18 / 15.38%|

Original geometry changed seven images; no total exact gain; field variant candidate reach8/18 vs original3/18. Original photos are substantially harder (or distribution differs). Combined evidence with M20 oracle shows acquisition/recognition and document framing are limiting, not another generic ranker. This does not establish causal source preprocessing impact because images may differ in other ways.

Next: use truly independent rights-cleared data with text-line/character transcripts and actual image geometry; evaluate OCR character/surface recall independent of extraction, then document-level training from lawful labels only. Consider official ExpressExpense MIT images + available openly released transcriptions/corners (verify source and derived labels, no form/contact) or previously unused rights-cleared CORD image/text groups; do not make another Turkish ranker sweep on already exposed images. Remaining 47 metadata-eligible Turkish entries before future overlap screen; exclude all 140 previous selections including quarantines. No runtime LLM, no frontier parity claim.

Exact cached replay of both aggregate experiments; tests passed. Reproduce with prior research modules on PYTHONPATH:
`python intake22.py <Turkish M20 private> <M21 private> <M22 private>`
`python m22.py <Turkish M20 private> <M21 private> <M22 private> <M15 private>`
`python original22.py <Turkish M20 private> <M21 private> <M22 private>`
`python test_rectify22.py`.
