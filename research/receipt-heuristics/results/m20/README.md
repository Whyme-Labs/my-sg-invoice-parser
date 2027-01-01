# M20 — independent Turkish receipt field-box and locale diagnostic

Research only; no production changes. No data, raw OCR, images, crop text, per-document fingerprints or model parameters committed. No training on this corpus pending rights/privacy verification.

## Provenance and source alignment
[SCU-CENG Turkish Receipt Dataset, pinned revision f88a3cbf8c04be5e86460b7f19c5e11fa14df305](https://github.com/SCU-CENG/Receipt-Dataset/tree/f88a3cbf8c04be5e86460b7f19c5e11fa14df305) author repository describes mobile receipt field detection and OCR, 1,068 images. [License](https://github.com/SCU-CENG/Receipt-Dataset/blob/f88a3cbf8c04be5e86460b7f19c5e11fa14df305/LICENSE) explicitly identifies field detection dataset and MIT but credits Matterport, Inc., not the repository's authors; underlying receipt rights/redaction/consent not independently verified. Only bounded public-source local diagnostic, no training or export. No verified author KIE performance numbers found in primary repo; no SOTA/frontier parity claim.

Tree metadata: 1,068 original images (2.06 GB) and 1,068 per-document KIE label files; separate field-image directories 854 train, 214 test (1.48 GB, not downloaded in full). COCO 11,493 train and 2,797 test boxes across nine classes; all polygons agree with XYWH extent within one pixel, all positive and inside image bounds, notwithstanding bbox_mode=0. All 1,068 field filenames join label and original stems. One exact encoded field-image Git blob overlaps train/test despite distinct filenames; quarantine it. Near-family independence across all unacquired source images not proven. Pin selected actual bytes against Git object SHA and size.

Train/test COCO SHA-256:
- train 218e0fa2df20c33fd559cbdfdc15044d96ebe5177b1aaf075966e0493be9f71b
- test c19a7a9a1e08d32046d8de850dabb05f36cab756316c04945952b73661e5baaa

Freeze 48 from 187 test images satisfying one company/total field box, ≤3 MB and no exact train blob. Selection 6292390386d956c00da79d638be202ce6b96d2040ccdc78f713c9be1178d6016. Acquire exactly these 48 field images and 48 KIE labels (bounded bytes; local cache ~76 MB includes source metadata/model). Compare all previous ReceiptBench, CORD, ReceiptQA, KORIE, SROIE image fingerprint lists, and SROIE/ReceiptBench normalized seller labels. Zero selected matched prior visual or seller label criteria, not proof no overlap. Group overlapping encoded/dHash images or exact normalized company names transitively within selected; 36 components. One representative each, six narrow local OCR contact-pattern excluded, 30 scored. One total label unparseable under fixed exact-cents rule; no reconstructed values. Field image dimension matches annotation. This is not a comprehensive privacy assessment, full train/test family audit or independent gold verification.

## Matched actual OCR and field localization
Existing Tesseract, same capped image resolution, PSM6 and PSM11, English data and new local Turkish language data from [official tessdata_fast 4.1.0 commit 65727574dfcd264acbb0c3e07860e4e9e9b22185](https://github.com/tesseract-ocr/tessdata_fast/tree/65727574dfcd264acbb0c3e07860e4e9e9b22185) Apache-2.0. No package/system installation. Turkish file SHA 7393381111e1152420fc4092cb44eef4237580d21b92bf30d7d221aad192c6b7; existing English SHA 7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2. Locale parser accepts explicit decimal point or comma with exactly two fractional digits and valid grouped thousands, preserves exact cents, no guessing ambiguous one-separator forms. Rank only observed numbers, Turkish total/non-total cue and physical row geometry. Same M19 merchant candidate fusion, no merchant dictionaries. Two isolates with annotation-provided field box: full-page OCR words overlapping at least half of word area, then re-OCR crop at original pixel resolution (Turkish only). **Oracles are localization diagnostics, not deployable results.**

| Variant | Company exact / F1 | Total exact / F1 |
|---|---:|---:|
| Prior English OCR + existing rules |1/30 / 3.51%|0/29 / 0%|
| Same English OCR + Turkish amount cues/locale |1/30 / 3.51%|9/29 / 35.29%|
| Turkish OCR + locale |1/30 / 3.45%|10/29 / 38.46%|
| English full OCR, known field box |1/30 / 4.76%|7/29 / 34.15%|
| Turkish full OCR, known field box |1/30 / 4.76%|8/29 / 40.00%|
| Turkish OCR of actual annotated field crop |9/30 / 31.03%|11/29 / 47.83%|

Full-page total 10 rescues / 0 regressions vs unsuitable English prior, with Turkish candidate reach 14/29; still 13 wrong among 23 accepted. Locale cues contribute more than new OCR language. Company candidate reach 1→3/30; known box full-read reach 3, actual crop reach 9. Crop rescued 8 company cases that full prediction missed, 6 not reachable in full pool. Crop exact is still only 9/30; even annotated box cannot solve recognition and ambiguous labeling. Total crop is not unambiguously better: six rescues but crop not universally correct, and recognition/crop need independent field detection. No promotion.

All 180 calls for scored rows succeeded; mean two-view English 2.35s, Turkish 2.25s, two oracle crops 0.43s extra, local sequential CPU; not hardware/general runtime guarantees. Four synthetic tests and exact cached aggregate replay, no production change. No model API calls.

Next: stop indiscriminate generic reruns. Test blind geometric field-region proposals (document deskew/canonical orientation, header band and amount-right alignment), evaluate IoU/candidate reach vs gold box before recognition. Add explicit locale/range constraints using independently authored fixtures, score new untouched source-family holdout. Remaining source 139 metadata-eligible unselected before further group screen; exclude all 48 M20 selected including repeats/privacy. Source rights uncertainty = no target training, only local diagnostics. If need learned geometric detector, use verified rights-cleared CORD roles and synthetic data; never train using evaluation labels and call that new held. 

Reproduce `python intake20.py <private folder>` with pinned tree/COCO files, `python m20.py <private folder> <M15 private folder>` with prior modules on PYTHONPATH, `python test_m20.py`. Only code/aggregates committed.
