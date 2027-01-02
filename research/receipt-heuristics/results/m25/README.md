# Receipt M25: item-title key information extraction and numeric-order diagnostic

Research-only. No production invoice parser changes, external inference calls,
runtime LLM, source-model fitting, or raw record/label/weight redistribution.
This milestone benchmarks **post-text item-title extraction**, not OCR acquisition
or invoice/receipt-level field extraction. The source is the same pinned
[ReceiptSense/CORU](https://huggingface.co/datasets/abdoelsayed/CORU/tree/b032b74f26346da8c4c090d37079b51adbadcb6d)
release as M24, whose card metadata/body license statements disagree; the
[paper](https://arxiv.org/html/2406.04493v2) describes consent and redaction
but cannot independently establish source rights. Evaluation is local only.
No source records are used to fit an algorithm or to construct a brand lookup.
Train/validation files are used only for schema and overlap audits.

## Source quarantine and evaluation

Pinned IE CSVs are SHA-256 verified (7,000 train / 1,500 validation / 1,500
test). Their features include Item_Name and class (not used at inference)
plus eight target fields. Title names, not the source labels, are the
recognizer input. Normalized title matching removes 194 test rows that
repeat train or validation names. Four further rows have conflicting
target tuples for the same name; eleven identical-name/identical-label
duplicates are collapsed. Final cohort: 1,291 unique exact-name-disjoint
rows. A stricter numeric-masked-name sensitivity removes 60 more rows
(1,231 rows / 1,229 distinct templates). This is a product-string grouping,
not proof of independent receipt, merchant, or barcode families.

Each candidate has a status and an exact source-character interval:

* **explicit**: a recognized unit, count, package or labelled monetary
  role with a source span. This remains a provisional parse, not a verified
  receipt fact.
* **hypothesis**: a literal first word as a possible brand, or naive
  number/ambiguous unit. It is not asserted as a known brand or quantity.
* **dataset_default**: an assumed count of one or generalized package
  solely to test the benchmark label convention, with no source span.
  It is explicitly not evidence.
* **unknown**: no unique supported candidate, including conflicting
  quantity, weight, pack or price candidates.

Arabic digits/decimal punctuation, case, diacritics and selected spelling
variants are normalized with source character offsets retained. Physical
quantity grammar distinguishes mass from volume, and repeated incompatible
amounts are refused. Single-letter Arabic shorthand (ج/ك) is ambiguous
and not asserted as weight by the scoped grammar; the naive baseline treats
it as a hypothesis. A Unicode fraction is not silently split into decimal
digits. Labelled price and total operands are isolated from weight and
multipliers. A count-unit word in a quantity phrase cannot become a
competing packaging type.

Four fixed variants:

1. **Naive:** first word as brand candidate, first number as quantity and
   price hypothesis, first numeric-unit and pack mention.
2. **Role:** explicit bilingual count/weight/pack/price/total grammar and
   first-word brand hypothesis.
3. **Role + default:** same grammar plus explicit *unobserved dataset
   convention* count=1 and package defaults if no competing explicit cue.
4. **Strict:** role grammar, brand only when text has explicit brand marker,
   no defaults.

No fitted model, no target labels supplied to the inference functions. Aliases
are manually authored based on common bilingual units/packaging and the
published schema, not harvested from source labels into a learned lookup.
Initial controlled fixtures found a count-unit/packaging collision (26 field
errors). We fixed the grammar on those authored cases, added a fraction
and ambiguity regression check, then reran the same source cohort from
scratch. The cohort had already been exposed, so the corrected result is
a retrospective diagnostic, not a fresh independent confirmation. No
adjustment selected from test label outcome.

F1 is positive-value exact semantic match (wrong emitted value contributes
both false positive and false negative); absent/absent is not a positive F1
hit. Canonical match uses bilingual unit/pack aliases, decimal normalization
and metric mass/volume conversions without conflating dimensions. The
raw-span/source-label normalized equality and all-row accuracy are reported
separately; unobserved defaults remain clearly labelled. The historical
paper Table 4's Mistral-7B three-shot F1 80.26 is **overall across eight
attributes**, not the Brand/Weight/Quantity triplet, and its scoring,
prompt and exact sample do not match our protocol. We cannot claim an LLM
win. The paper's high sparse monetary-field scores particularly need
metric verification: an always-null prediction achieves 1,208/1,291
(93.57%) all-row Price accuracy and 1,209/1,291 (93.65%) T.Price accuracy
while extracting none. Always-null positive F1 is zero.

## Final corrected results on 1,291 exact-name-disjoint titles

| Variant | Brand F1 | Weight F1 | Qty F1 | Pack F1 | Unit F1 | 8-field macro F1 | Brand/Weight/Qty macro | All 8 exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive | 58.7% | 89.8% | 18.4% | 13.7% | 91.9% | 40.15% | 55.62% | 0 |
| Role | 59.5% | 86.3% | 7.9% | 14.2% | 88.1% | 36.99% | 51.22% | 2 |
| Role + default | 59.5% | 86.3% | 91.9% | 53.0% | 88.1% | 52.34% | 79.22% | 272 |
| Strict | 0% | 86.3% | 7.9% | 14.2% | 88.1% | 29.55% | 31.38% | 0 |

The role/default apparent 12.19 pp 8-field macro gain (descriptive paired
numeric-template bootstrap interval +11.48 to +12.89 pp) and 23.59 pp
triplet gain are largely unobserved defaults, not proof of improved explicit
extraction. On the 1,231 numeric-masked cohort, corresponding macro
40.10→52.31%, triplet 55.41→78.94%, full exact 260/1,231.

* Quantity: first-number baseline 208 correct of 974 proposals. Scoped
  grammar 53/60 correct (88.3% precision), but only 53/1,289 labelled
  quantities recovered. On the 146 non-one gold rows, explicit grammar
  47 correct/48 proposed (32.2% recall), versus naive 89/145 proposed.
  Of 1,229 unobserved count defaults, 1,131 match source labels and 98 do
  not (including 96 genuine non-one cases). Do not assign these blindly
  to real receipts.
* Weight: scoped grammar 654/679 correct; naive 710/744. Of 56
  present-weight cases correct only in naive, 55 use ambiguous shorthand
  and one has conflicting weight values. The next improvement should
  learn disambiguation from validated contextual evidence, not declare
  all shorthand mass.
* Brand: 680/1,258 first-word hypotheses correct; zero explicit brand
  marker predictions in this cohort. A grounded brand candidate selector
  is still needed. No source-label dictionary was fit.
* Pack: 99/150 explicit candidates correct; 570/1,135 default packages
  match labels, rest wrong. Currency-labelled price/total has zero
  positives on these titles. Naive price guesses 46 correct and 928
  wrong; no reliable price-role evidence in this input.
* 104 authored controlled cases (96 EN/AR/mixed compositions plus eight
  ambiguity/missing controls) all passed strict grammar, 832/832 field
  assertions, zero incorrect affirmative fields. Role with brand hypotheses
  passes 96/104; defaults worsen false affirmative fields. Controlled
  grammar coverage is not naturalistic accuracy.

## Fresh numeric reading order diagnostic (M24 continuation)

Separate from title KIE, we executed 108 local Tesseract calls on 36 new
CORU Arabic/mixed line crops with reference numbers, one provisional
filename-root each. Both corrected and invalid first-pass M24 selection
digests are replayed and their combined 156 roots excluded, along with
M24 ReceiptQA exact overlap, duplicates and narrow gold contact screen.
Three more crops were removed from every variant by paired output screening;
33 retained (16 Arabic,17 mixed), 53 reference numeric sequences, no
execution failures. The gold script/numeric presence is evaluation stratification,
not recognizer input.

| OCR | CER | WER | Numeric sequence exact | Numeric multiset exact | Numeric tokens matched | Bag word recall |
|---|---:|---:|---:|---:|---:|---:|
| Fast English+Arabic TSV | 76.62% | 98.26% | 16/33 | 17/33 | 33/53 | 40.70% |
| Best Arabic+English TSV | 73.96% | 97.67% | 16/33 | 16/33 | 30/53 | 37.21% |
| Best Arabic+English plain, format controls stripped | 72.69% | 95.93% | 16/33 | 16/33 | 30/53 | 43.02% |

Only one fast crop is multiset-correct but ordered-wrong; none for best.
Numeric token acquisition, not order alone, is the larger bottleneck.
This is a fresh crop-root diagnostic within the same archive, not fresh
merchant/receipt-family validation or a language selector training sample.
Retain strict ordered numeric exact as the KPI.

## Verification and follow-up

Nine item fixture groups and two numeric-order fixture groups pass.
Five aggregate computations are exactly replayable (input splits, paired
bootstrap, controlled cases, error decomposition, numeric crop cache).
Source raw files, title labels, images, model weights and raw OCR results
are not committed. Only code and aggregate metrics, source and selection
digests, and measured local timings. No runtime LLM calls or external OCR.

```sh
python -m unittest -v test_m25 test_numeric25
python m25.py PRIVATE_CORU_IE_DIR timing.json
python paired25.py PRIVATE_CORU_IE_DIR
python diagnose25.py PRIVATE_CORU_IE_DIR
python controlled25.py
python numeric25.py PRIVATE_M24_ROOT FAST_TESS BEST_TESS RQ_FINGERPRINTS PRIVATE_NUMERIC_CACHE
```

The numeric test uses neighboring M24 `m24.py` and `bidi24.py` and prior
receipt fingerprints and both local M24 seals (not released). Set the
research folder on PYTHONPATH. All source files are pinned. Timing excludes
OCR, input I/O, and model initialization; it is not end-to-end latency.

Next: learn a context-sensitive, span-anchored brand/quantity/weight role
ranker using a rights-confirmed labeled source or independently authored
training data, and evaluate on a genuinely new product/receipt family
cohort. [WDC-PAVE](https://webdatacommons.org/structureddata/wdc-pave/)
has human-verified explicit product attributes, nulls and product cluster
IDs, with official GPT-4 historical comparisons; its public page/author
repository did not state a clear underlying text license, so use it for
local diagnostics only unless provenance and rights are established.
[Open Food Facts](https://huggingface.co/datasets/openfoodfacts/product-database)
has open database terms and structured brand/quantity fields, but metadata
not present in title is not extraction truth; verify applicable license and
derived-work requirements and do not redistribute records. The actual receipt
acquisition, brand, and absent-field gates remain unproven; no promotion.
