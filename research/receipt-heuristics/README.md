# Token-free receipt extraction research

This research directory is deliberately separate from the existing OpenClaw skill, Worker, billing, tax APIs and deployed behavior. It explores classical CPU-only receipt extraction and selective OCR observations. **No runtime LLM tokens, no billing calls, no financial authority.** No raw receipts, OCR cache, merchant identities or trained model weights are committed. Dataset access and commercial rights must be separately reviewed. Download source data only to authorized local scratch; never commit it.

## Milestones

| Milestone | Evidence | Finding |
|---|---|---|
| [M0](results/m0/README.md) | CORD-v2 reference boxes | Total F1 94.51%; annotated tax F1 90.41%; not actual OCR. |
| [M1](results/m1/README.md) | 80 distinct SROIE merchant families | Reference 77/80, raw OCR 47/80; candidate reachability 58/80. |
| [M2](results/m2/README.md) | 44 new held merchant families | Reference 43/44, raw OCR 29/44. Selective reread raises reachability 33→36 using 59 calls vs 88 fixed; exact 28/44, 8 wrong, 8 abstain. |
| [M3](results/m3/README.md) | Last 29 unseen SROIE groups | Fixed whole-image reread 24/29 vs 21/29 single, 3 rescues, no regressions. Numeric joins recover one candidate, not final output. |
| [M4](results/m4/README.md) | 48 previously reference-exposed CORD receipts, first actual OCR | Reference macro F1 92.4%, actual single 26.0%, adaptive 27.8%; candidate reach 52→64/154 with full reread. Major OCR bottleneck, no promotion. |
| [M5](results/m5/README.md) | FATURA v2 synthetic invoices, 38 unseen template families | Total F1 47.5→78.1% with crop reread; 11 rescues, zero regressions. Upscale reaches 36/36 values but ranks only 17 correctly. |
| [M6](results/m6/README.md) | ReceiptQA real 48 merchant-label groups, new source | Bilingual sparse total reach 42/48, exact 21/48, F1 48.8%; ranker remains major bottleneck. |

No result is suitable for automatic accounting. M0–M6 use different held samples/modalities; do not compare them as a longitudinal accuracy series. Existing parser remains the production path; M3 exhausts independent SROIE family samples; M4 measures actual images from previously reference-exposed CORD, not independent new data. M5 adds disjoint synthetic invoice layouts; M6 independently evaluates actual ReceiptQA images (research-only). Next: header/line-item fields, stronger ranker, more independent real and matched reference data.

## Run

Use Python 3.12 with NumPy, scikit-learn, SciPy, PyArrow, Pillow and local Tesseract English language data. No external inference or paid calls. From this directory:

```sh
python predict.py sample.json
python test.py && python test-sroie.py && python test_m2.py && python test_m3.py && python test_m4.py && python test_m5.py && python test_m6.py
# Optional dataset experiments (downloads ~1.4 GB total; choose local scratch outside repository):
sh fetch-cord.sh /path/to/cord
sh fetch-sroie.sh /path/to/sroie
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmark.py /path/to/cord > /tmp/cord-new.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python sroie.py /path/to/sroie /path/to/cord /tmp/m1-timing.json > /tmp/m1-new.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m2.py /path/to/sroie /tmp/m2-local > /tmp/m2-new.json
python m2.py /path/to/sroie /tmp/m2-local replay > /tmp/m2-replay.json
python matched.py /tmp/m2-local > /tmp/m2-matched.json
python diagnostics.py /path/to/sroie /tmp/m2-local > /tmp/m2-diagnostics.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m3.py /path/to/sroie /tmp/m3-local > /tmp/m3-new.json
python m3.py /path/to/sroie /tmp/m3-local replay > /tmp/m3-replay.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m4.py /path/to/cord /tmp/m4-local collect > /tmp/m4-new.json
python m4.py /path/to/cord /tmp/m4-local replay > /tmp/m4-replay.json
python m4_diagnostics.py /tmp/m4-local/private-cache.json > /tmp/m4-diagnostics.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m5.py /path/to/fatura /path/to/cord /tmp/m5-local collect > /tmp/m5-new.json
python m5.py /path/to/fatura /path/to/cord /tmp/m5-local replay > /tmp/m5-replay.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python m6.py /path/to/receiptqa /path/to/cord /tmp/m6-local collect > /tmp/m6-new.json
python m6.py /path/to/receiptqa /path/to/cord /tmp/m6-local replay > /tmp/m6-replay.json
```

Results directories are original aggregate milestone evidence. Timing varies by machine; compare substantive metrics, not wall-clock JSON hashes across different OCR runs. M2 private-cache.json must stay local. Only code, fictional examples, and aggregate statistics may be added here.
