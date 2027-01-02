# M27 — licensed vocabulary and independent brand boundary diagnostics

Research-only item-title extraction; no production behavior change,
runtime LLM, paid API, or real customer receipts modified.

## Data and contractual split

- USDA FoodData Central [API and data license](https://fdc.nal.usda.gov/api-guide/)
  states CC0 public domain. Seven bounded Branded search responses,
  crackers, juice (M26) and tea, pasta, biscuits, cereal, sauce (five
  additional calls via documented demo endpoint); 100 records each.
  No credential creation, no paid calls, no raw data publication.
  All seven immutable response hashes verified at load; remaining
  demo quota on final call 5, further requests stopped.
- Source catalog data is **not** title-explicit annotation. Metadata
  brandName, brandOwner, description and UPC provide lexical material
  for *synthetic* title compositions with known injected brand boundaries.
  Do not imply that a product has a specified fictional quantity or
  weight. Of 700 records, missing identity 71, brand already literal
  within description 72, 557 eligible before dedup, 464 distinct
  brand/description compositions. Connected components link normalized
  brand, owner, description and UPC; disjoint identity keys checked
  after split. 118 connected families; one giant (257 of 464 dedup
  rows) placed in held test by fixed hash split, not moved after scoring.
  Train76/cal20/test22 families with 119/44/301 catalog rows and
  952/176/1806 synthetic examples. Extreme size imbalance is an
  important limitation; synthetic test is not independent products
  in equal numbers or real receipt quality.
- New candidate grammar includes alphanumeric brands, punctuation,
  ampersands and up to 6 contiguous whitespace-delimited tokens
  with exact source spans. Compare M26 original synthetic-trained head,
  first word, M25 role, M27 broad-candidate shape classifier, and same
  M27 shape+train-only product/brand token frequency features. 376
  numeric coefficient bytes for lexical head excludes vocabulary and
  full serialized size; no weights or lexicon exported. All observed
  spans remain unverified hypotheses. Separate null option in initial
  head; group calibration never meets 5% wrong-family bound. At .98
  only 1 accepted with 0 wrong, upper 95%; threshold 1.01 abstains all.
- **Fresh external diagnostics:** [ExtractGPT](https://github.com/wbsg-uni-mannheim/ExtractGPT/tree/3f96461b28bd3f0c8ac7c479d595969a9b77d0ab)
  processed OA-Mine and AE-110k source. Repository Apache-2.0, underlying
  retailer product-title rights and annotations independently unverified,
  therefore diagnostic only, no source fit, raw copies or derived
  label publication. OA-Mine original [repo](https://github.com/xinyangz/OAMine)
  and published AE-110k benchmark are distinct e-commerce datasets, not
  receipts. Train files used only for exact/numeric-masked input overlap
  quarantine. Source lacks stable product IDs; group observed gold
  brand values for diagnostic intervals, not verified merchant/brand
  ownership. Missing attribute fields not treated as null; explicit
  n/a only is null. OA-Mine test491, train1452; 18 missing Brand,
  10 overlapping train title/masked title, 463 retained/343 brand
  families, 7 match a USDA fit brand by normalized identity, strict456.
  AE-110k test524, train1568; 328 missing Brand Name, 196 retained/
  118 groups, 167 explicit positive, 29 annotated null, no USDA training
  brand overlap. No source-title leakage into model training.
- Prior 94 WDC titles and prior 1291 CORU receipt item-title records
  are retrospective repetitions, not fresh validation. Metric positive
  F1, with wrong value counting as FP/FN; oracle span reach only.

## Initial model result: brand boundary bottleneck persists

| brand F1 | first word | M26 | M27 shape | M27 lexical | broad candidate oracle |
|---|---:|---:|---:|---:|---:|
| synthetic held | 8.64% | 32.23% | 36.79% | 15.25% | 99.16% |
| OA-Mine new | 33.48% | 20.73% | 15.66% | 2.01% | 98.69% |
| OA-Mine unseen USDA brand | 33.11% | 20.83% | 15.83% | 0.41% | 98.67% |
| AE-110k new | 75.48% | 29.75% | 2.22% | 0% | 100% |
| WDC prior | 44.68% | 29.79% | 5.48% | 0% | 99.47% |
| CORU prior | 58.67% | 48.24% | 19.16% | 0.58% | 99.41% |

Candidate oracle OA-Mine 421→451/463; AE-110k 166→167/167
positive. Same candidate set and training rows with vocabulary prior
caused severe out-of-domain collapse. Restrictive null head was
overconfident about abstention; on AE-110k it returns no positive at
all. On OA-Mine only 34 proposed, 5 correct, and after matched USDA
fit brand exclusion 1/30. Synthetic exact record count can be inflated
by correct null decisions: positive F1 is the diagnostic of interest.
The simple leading-word baseline is stronger than previous general
ranker on all real sources. Do not promote any learned head or force
output based on candidate presence.

The follow-up pairwise experiment separates candidate ranking from
the decision to assert a brand. It trains only explicit injected
brand rows, preferences against overlapping boundaries and contextual
negatives, weights each train family equally, and outputs a forced
top candidate for **diagnostic ranking only**. It uses the same already
exposed external titles; do not claim a new held-out model selection.

| forced brand ranking F1 (retrospective) | shape pairwise | shape+lexical pairwise | first word |
|---|---:|---:|---:|
| synthetic calibration | 33.77% | 46.75% | 8.44% |
| synthetic held | 47.51% | 33.69% | 8.64% |
| OA-Mine | 20.95% | 4.10% | 33.48% |
| OA-Mine unseen USDA fit brand | 20.83% | 2.85% | 33.11% |
| AE-110k | 67.77% | 0% | 75.48% |
| WDC prior | 18.09% | 0% | 44.68% |
| CORU prior | 51.51% | 4.14% | 58.67% |

Both pairwise fits: 798 reachable positive synthetic rows, 15,286
preferences across 76 train families. Shape-only ranker recovers
123/167 AE positives, compared with 54 M26 and only 2 initial
M27 shape+null. It wrongly emits 73/196, however, including all
29 explicit n/a. First-word resolves 137 positives. On prior
CORU shape pair 597 correct vs M26 540, still below first word 680.
Lexical prior remains poor even with forced candidate ranking,
so the failure is not merely incorrect null calibration. The
synthetic cal gain of lexical prior reverses on held families and
real sources. Do not use catalog tokens as portable brand-boundary
priors without independent validated evidence. Better source
supervision, structural role selection plus conservative abstention
are required. Labeling more training data of the same synthetic
style is insufficient.

## Reproduce

From research/receipt-heuristics, with existing m25/m26 modules,
Python3.12/scikit-learn/NumPy; place privately downloaded files
at directory arguments. Source hashes verify at load. USD
FoodData Central source credit: U.S. Department of Agriculture,
Agricultural Research Service, Beltsville Human Nutrition Research
Center, FoodData Central, accessed January 2, 2027.
```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python test_m27.py
python test_pair27.py
python m27.py /private/usda /private/extractgpt /private/wdc /private/coru > results.json
python pair27.py /private/usda /private/extractgpt /private/wdc /private/coru > pair.json
```
9 controlled tests: exact alphanumeric/punctuation source anchors,
catalog lexical ablation, omitted field not default, template
disjointness, empty candidate handling, pairwise fit only positive rows,
score bounds and observed span. Source identity disjointness assertions
in intake; group audit includes giant family imbalance.

## Next actual KIE benchmark

WildReceipt, official [MMOCR source](https://mmocr.readthedocs.io/en/dev-1.x/user_guides/data_prepare/datasetzoo.html#wildreceipt)
and [paper](https://arxiv.org/abs/2103.14470). Official archive
185,323,520 B SHA256
`f47646e16033d95c85a0b3a180a39d90cc354a729e51a280211b2fe7cae532bd`,
local read-only, official docs license N/A. No source fit or raw
redistribution; actual receipt contacts present. All 1,267 train /
472 test labeled images found, 53,218/19,267 boxes, 26 classes incl
Ignore/Others. Test product item 2,371, quantity 1,513, price 2,263,
subtotal 369, tax 365, total 576 boxes. Train annotation hash
`46e532c448e74b9f3d381137b4e40c260b72ab846324ed37700b63eaab965908`,
test hash `9f75343800ffbf389067212c45cd6934dbe8c29fd9cef9543b8124da78ab49c3`,
class list `655f34c22c84f747a5dc9af0347c41dada58315ff284e0b92099b94264060f80`.
No exact image/path overlap between official splits, 4 normalized
store hashes cover 6 overlapping test receipts; 430 train store labels
missing, so this is not definitive template holdout. Exclude overlap
and near-duplicates to previous receipt datasets. Contact/address/tel
labels in 966 train and 409 test receipts; no raw outputs, exclude
private/contact fields. Box-role KIE and actual OCR evaluate separately
and historical SDMGR comparisons must be protocol-matched or clearly
separate. No inference or scoring performed in intake.

An explicit post-run overlap audit compared retained external titles
with the full generated USDA fit title set: zero exact normalized
and zero numeric-masked title matches for either OA-Mine or AE-110k.
This does not establish absence of unmeasured paraphrase/product overlap.
