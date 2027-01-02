# M26 — synthetic span-role training and external transfer

Research only, no production parser change, no runtime LLM, no paid API.
The objective is to learn which **observed span** has a particular item role,
not score unobserved quantity or package defaults as evidence. This is
post-transcription title extraction, not receipt OCR or full KIE.

## Experimental contract

- The only fitted examples are explicitly authored English/Arabic product
  title constructions. 576 train (24 template-language families),
  384 calibration (16), 480 test (20). Template IDs, complete texts,
  brand strings and product vocabulary are partitioned. A construction
  may omit one or more roles; no default count is inserted. Some templates
  share compositional components, so this is controlled transfer, not real
  product-family validation.
- Candidate generation: 1–4 contiguous word spans for brand, explicit
  numeric+unit spans for weight, and integer spans for quantity; exact
  offsets into unnormalized input. The broader weight candidate grammar
  includes ambiguous Arabic single-character units as hypotheses; fluid
  ounces and mass ounces remain distinct. Three logistic classifiers
  choose a span or null using geometric, casing and local role-cue
  features; 744 numeric coefficient bytes (not total serialized size).
  All output spans remain unverified hypotheses. Calibration is
  group-level, with a prespecified zero-error one-sided 95% bound <=5%;
  no qualifying threshold, so selective mode accepts nothing.
- **WDC PAVE**: official benchmark [project](https://webdatacommons.org/structureddata/wdc-pave/),
  [source commit](https://github.com/wbsg-uni-mannheim/wdc-pave/tree/66a4cfd75087353d05471ae452a1a4a1fc9075af).
  Website links to earlier paths now 404; pinned Git tree lists
  `data/processed_datasets/old_structure/wdc/{test,train_1.0}.jsonl`.
  Official source release claims public research benchmark;
  repository and tree have no explicit license, and web retailer content
  rights are not independently verified. Thus local diagnostic only:
  NO fit, source text, label copies or weights from WDC. Train file used
  solely for title/cluster overlap check. 354 test, 1066 train;
  test grocery 20 and office 74 (94 unique clusters, none overlap train
  cluster or normalized title). Target accepts only source annotations
  marked title pid=0; missing attribute schema excluded. 5 pack-quantity
  and 2 size/weight annotations not unambiguously normalizable excluded
  from respective field denominators (not marked null). Exact source
  alternatives normalized using field-specific rules; not the official
  full benchmark metric. Source files pinned by SHA256 in code.
- CORU prior M25 title cohort only, exposed retrospective (not a new test);
  identical 1,291 and 1,231 numeric-masked cohorts and existing seals.
  CORU labels often encode an unobserved count of one; no source fit,
  export, or assumption that this matches explicit evidence.
- Positive F1 is 2TP/(predicted positive + gold positive). A wrong value
  contributes FP and FN. Exact record counts omit an inapplicable
  field in WDC; no credit for a null when a visible annotated value
  is present. Oracle chooses an already generated matching candidate,
  which measures reach, not a usable model.

## Results

| cohort | naive 3-field macro | M25 role macro | learned macro | exact learned / baseline role |
|---|---:|---:|---:|---:|
| synthetic held templates | 46.24% | 65.89% | 83.00% | 235/480 vs 73/480 |
| WDC external title-only diagnostic | 52.42% | 46.78% | 55.33% | 15/94 vs 26/94 |
| CORU exact-title retrospective | 55.62% | 51.22% | 53.80% | 71/1291 vs 30/1291 |
| CORU masked-title retrospective | 55.41% | 50.97% | 53.44% | 68/1231 vs 28/1231 |

WDC learned weight 12/12 positives and 6/6 nulls (one extra correct
positive over M25); number-of-units F1 16.92% naive → 36.19%, with
19 correct of 64 affirmative choices, 45 wrong and 22 missed positives.
Brand F1 44.68% → 29.79%; candidate oracle reaches 91/94 brand values,
so the main issue is ranking, not missing spans. Record exact regresses
versus M25 role. On CORU, number-of-units F1 7.86% M25 role → 23.42% but
incorrect affirmative 7→91; weight correct 654→710, candidate oracle
712, but same 710 as naive. Brand correct 680→540. Oracle triplet macro
75.75% partly bounded by default-heavy source counts. Not a frontier
LLM comparison. WDC project reports historical GPT-4 90.54 extraction
on all 70 attributes with example values/demonstrations; different task,
data and scoring. Do not compare as a matched result.

Ablation removes local role markers and neighboring weight cues, fits
again on the same synthetic training only: WDC quantity F1 drops from
36.19% to 13.33%, while CORU quantity F1 increases from 23.42% to 24.98%.
The context helps on one external source but not on the other.
Calibration threshold .99 still makes a wrong prediction in one of 14
accepted families; even zero wrong across 14 would have a 19.3% upper
bound. No qualified gate, no deployment. The mixed negative transfer
supports role-specific routing and actual source-neutral lexical evidence,
rather than blindly substituting a learned ranker for the original rules.

## Reproduction

From research/receipt-heuristics with prior M25 module, Python 3.12,
NumPy/scikit-learn. Place the immutable WDC files and M25 CORU files
in private local directories (do not add them to Git). Run:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python test_m26.py
python m26.py /private/wdc /private/coru > results.json
python ablation26.py /private/wdc /private/coru > ablation.json
```

Six tests cover source-offset anchoring, independent template/brand split,
candidate reach, distinct fluid/mass ounces, exact role values and null
gate. Initial metrics pass encountered missing Weight field on office
records; corrected to skip undefined schema, not treat them as absent.
A later correctness fix separated fluid from mass ounces and used M25's
exact source split. Only aggregate outputs retained in repository.

## Next data intake (CC0)

USDA FoodData Central [licensing](https://fdc.nal.usda.gov/api-guide/) states
CC0 public-domain. Two bounded documented DEMO_KEY searches of the Branded
dataset (crackers and juice, 100 each) were successful, using only two
requests and no registered credentials. Local JSON responses SHA256:
crackers `a7ebaf2178c3377ba557d60bcf1bf532d51baa9dc24fb646ff74199401cb3e91`;
juice `631e6b9450a5bc280f9b986db5eaa3c46394e54f752f011c7a3fad4cb8b6dc16`.
Each has 100 unique UPCs within category; brandName present in 94 and
89, but literal normalized brandName only 2 and 9 titles. PackageWeight
present 91 and 80, not literally present in any title. This is a catalog,
not ground truth for extraction. It can support licensed brand/product
vocabulary compositions with brand-owner/UPC family separation and
explicit injected span labels, then independent held-out diagnostic.
Do not treat catalog-only metadata as text evidence. Respect demo
limits (30/hour and 50/day; second response reported only 8 remaining).
No source rows published.
