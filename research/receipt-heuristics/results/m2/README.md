# Receipt heuristic learning M2: selective whole-image OCR

Research only. SROIE mirror `jsdnrs/ICDAR2019-SROIE` pinned at `bffe40c26759f3376ec2b3ae9031dbba54cd587c` (mirror lists CC BY 4.0); original scanned receipts may contain sensitive information, and their underlying rights are not established. No raw receipts, OCR words, numeric candidate lists, source keys or model weights included. No runtime LLM calls or accounting authority.

M1 merchant/template transitive quarantine reused. 28 unique dev families and 44 held families, disjoint from all 80 M1 held families, selected deterministically before reading any image. Train reference-based fixed structural ranker, 164 rows/123 independent families after quarantine. Source labels for exact cents only; company used for split only. Tesseract eng on CPU, one thread/call, max 20s. Compare PSM6, PSM11 and resized grayscale/autocontrast PSM4. Best value uses max score per view, small bonus for cross-view agreement (not independent confirmations). Policy search on dev only; 1.5 and 1.75 mean-call ceilings selected same policy: extra contrast4 when PSM6 score <.75; .10 consensus bonus; .65 cutoff. Test decisions do not use gold, source OCR text or other unobserved view outputs.

| Held 44 | Exact cents | Wrong accepted | Abstain | Candidate reachable | Mean OCR calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|
| Reference transcript, same ranker |43|1|0|44|0|n/a|
| PSM6 |29|13|2|33|1.00|0.754|
| PSM11 |24|17|3|27|1.00|0.851|
| Contrast4 |23|19|2|28|1.00|0.444|
| PSM6 + Contrast4 fixed |27|9|8|36|2.00|1.199|
| Dev-selected adaptive |28|8|8|36|1.34|0.905|
| All three, illustrative unselected |31|13|0|37|3.00|2.050|

Adaptive saves 29 of 44 extra calls vs always-two (33% total calls, 24% mean elapsed OCR time), gains one exact and reduces wrong by one. Compared with PSM6 no cutoff, it loses one exact but avoids five wrong acceptances. 15 selective rereads vs 32 hash-matched controls: 28 exact vs mean 26.41 (range 25–28), 36 reachable vs mean 34.09 (33–36); wrong acceptances 8 vs mean 7.06 (6–9). Post-evaluation same-cutoff baseline PSM6: 26 exact, 6 wrong, 12 abstain, 33 reachable. Thus the observation policy adds two correct and two wrong, not an unqualified improvement. Three-view reachability ceiling 37/44; reference 44/44. OCR remains the primary bottleneck. Small diagnostic sample, not production approval. Two separately generated metric replays from same private OCR cache byte-identical; actual OCR observations made once, not a second end-to-end run. 17 assertions.

## Run

Install Python numpy, scipy, scikit-learn, pyarrow, Pillow and Tesseract (tested 5.5.0). Obtain authorized pinned train/test parquets via supplied fetch-sroie.sh and verify source hashes. Put them in SOURCE. Run:

```sh
OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python m2.py SOURCE LOCAL_OUTPUT > LOCAL_OUTPUT_RESULTS.json
python m2.py SOURCE LOCAL_OUTPUT replay > REPLAY.json
python matched.py LOCAL_OUTPUT > MATCHED.json
python diagnostics.py SOURCE LOCAL_OUTPUT > DIAGNOSTICS.json
python test_m2.py
```

LOCAL_OUTPUT/private-cache.json is private, do not upload or redistribute. It contains numeric OCR candidates for local replay. Aggregate results, fixed policy, seal, matched acquisition control and post-evaluation diagnostics included. Future milestone: improve numeric recovery (character segmentation, punctuation normalization, label-aligned crops), compare against held unseen families, isolate gains vs harmonized thresholds. 
