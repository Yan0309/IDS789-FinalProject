# From Probability of Default to Expected Credit Loss

Start with [`notebooks/02_modeling_data_handoff.ipynb`](notebooks/02_modeling_data_handoff.ipynb). It inspects the complete selected vintages and demonstrates loading predictors, labels, chronological partitions and separate loss outcomes. The repository now also contains a reproducible PD, LGD, ECL and stress-testing layer in `src/credit_model.py`.

## Data and scope

The selected data are **all loans in the Freddie Mac Standard full annual archives for 2008, 2018 and 2023**, with all four quarters per year. Release 48 provides performance through June 2026. The three original ZIPs total **2,222,760,646 bytes (2.223 GB)**. Raw text stays compressed; cleaning streams nested quarterly ZIPs into Parquet. The 10 GB limit applies to all project data, including the earlier sample investigation, references, cleaned outputs, modeling outputs and temporary processing files.

**Completed:** 3,450,330 mortgages, 145,530,992 monthly records and 3,089,278 eligible labeled examples. All project data occupy approximately **6.03 GB**; the portable modeling folder is approximately **108.5 MB**. All 12 quarters passed uniqueness/key/linkage checks. The original data pipeline has 69 focused tests; the modeling layer brings the repository total to **76 passing tests**.

| Ready partition | Loans | 12-month events |
|---|---:|---:|
| Train | 1,062,566 | 16,933 |
| Validation | 486,876 | 1,034 |
| Calibration | 668,644 | 1,871 |
| Test | 871,192 | 5,549 |

The loss table has **7,803 eligible resolved observations**. The audits retain 416 loans with 2,844 internal missing months, 7 field-level value violations, and one source-cohort mismatch (one loan / 209 monthly records in the 2008 Q4 archive with a 2009 Q1 identifier). The mismatch stays in full cleaned data and is excluded from ready partitions by the identifier-year rule. The code-update audit is in `data/reference/ingestion_code_history/`.


2008 supplies crisis-era outcomes, 2018 supplies later development/calibration data, and 2023 supplies an out-of-time test. These deliberately selected vintages are not representative of the entire US mortgage market or all Freddie Mac originations over time. The earlier 250,000-loan annual samples are retained separately under `data/raw/` and `data/processed/freddie_inspection/`; do not append them to these full-vintage tables because overlapping loans would be duplicated.

## Teammate quick start

Create an environment from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter lab notebooks/02_modeling_data_handoff.ipynb
```

Python 3.12 was used. On the current machine the existing environment is one folder above the repository: `../.venv/bin/python`.

The portable handoff in `~/Downloads/data_files.zip` has been extracted into
`data/modeling/` and the processed summary files. Run the complete modeling
pipeline from the repository root:

```bash
.venv/bin/python -m src.credit_model all --force
.venv/bin/python -m pytest -q
```

The command audits the source sample, trains logistic and XGBoost PD models,
fits calibration only on the calibration partition, fits LGD only on development
resolutions, evaluates the 2023 test set, and writes:

| Output | Contents |
|---|---|
| `reports/tables/pd_metrics.csv` | Raw and calibrated AUC, KS, Brier, log loss and calibration ratios |
| `reports/tables/stress_scenarios.csv` | Baseline, adverse and severe ECL |
| `reports/tables/sensitivity_grid_bps.csv` | PD multiplier and recovery haircut grid |
| `reports/tables/modeling_report.md` | Concise results and limitations |
| `reports/figures/` | Default rate, calibration, ECL bands, scenario and sensitivity figures |
| `models/pd/`, `models/lgd/` | Frozen estimators used for the test and ECL calculations |

The first 2023 diagnostic showed that interest-rate levels and geography drove
material overprediction: the highest rate bins had `pred/actual` near 2.2-2.6,
and Florida reached 3.64. Variant B replaces note-rate levels with same-month,
same-term rate spreads and removes state, postal code and anchor month from PD:

| Variant | Model | AUC | KS | Brier | Mean PD / observed |
|---|---|---:|---:|---:|---:|
| A | logistic | 0.723 | 0.321 | 0.00670 | 2.74x |
| A | XGBoost | 0.722 | 0.333 | 0.00672 | 1.91x |
| B | logistic | 0.696 | 0.284 | 0.00632 | 0.65x |
| B | XGBoost | 0.744 | 0.387 | 0.00632 | 0.56x |

Variant B is selected for XGBoost because AUC improves and the absolute
calibration error falls, but it now underpredicts. Logistic remains on variant A
because its AUC loss exceeds the configured 0.01 tolerance. The selected
XGBoost model therefore has materially better ranking but still requires
recalibration before probability-level use.
### Temporal PD Recalibration

#### Motivation

The selected Variant B XGBoost model achieves an out-of-time ROC AUC of 0.7441 but substantially underpredicts the 2023 observed serious-delinquency rate. The original 2018 Platt calibration produces a predicted-to-observed ratio of 0.561, representing approximately 44% underprediction.

To investigate this issue, we conducted historical calibration diagnostics, population drift analysis, and temporal recalibration using a more recent Freddie Mac mortgage vintage.

#### Additional Calibration Data

The Freddie Mac 2021 Standard annual sample was introduced as a separate calibration dataset.

| Description | Value |
| --- | ---: |
| Original sample size | 50,000 |
| Eligible labeled loans | 43,676 |
| Observed serious-delinquency events | 173 |
| Observed event rate | 0.3961% |

The existing cleaning rules, feature engineering, and 12-month serious-delinquency target were retained. Calibration outcome windows end before January 2023.

The original training, validation, calibration, and test partitions remain unchanged. The trained XGBoost model was frozen throughout the recalibration experiment.

#### Calibration Methods

Two alternative calibration methods were evaluated:

- **2021 Intercept-only:** Adjusts the existing calibrated PD log-odds to account for changes in the observed event rate while preserving the original calibration slope.
- **2021 Platt:** Re-estimates the calibration intercept and slope using raw XGBoost predictions and observed outcomes from the 2021 sample.

Neither method retrains the underlying XGBoost model or uses 2023 outcome labels for fitting.

#### Retrospective Test Results

Evaluation uses the existing 2023 vintage test population of 871,192 eligible loans and 5,549 observed serious-delinquency events.

| Metric | Original 2018 Platt | 2021 Intercept-only | 2021 Platt |
| --- | ---: | ---: | ---: |
| Actual event rate | 0.6369% | 0.6369% | 0.6369% |
| Mean predicted PD | 0.3572% | 0.6174% | 0.5792% |
| Expected events | 3,112 | 5,379 | 5,046 |
| Predicted/actual ratio | 0.5609 | 0.9693 | 0.9094 |
| Underprediction | 43.91% | 3.07% | 9.06% |
| Brier score | 0.006316 | 0.006329 | 0.006312 |
| Log loss | 0.037676 | 0.036780 | 0.036645 |
| Calibration slope | 0.7652 | 0.7647 | 0.9408 |
| ROC AUC | 0.7441 | 0.7441 | 0.7441 |

Intercept-only recalibration reduces aggregate calibration error by approximately 93%, while Platt recalibration reduces it by approximately 79%. Both methods preserve the original model's discrimination.

The 2021 Platt method is recommended as the primary experimental candidate because it provides a better balance of calibration slope, risk-decile performance, log loss, and aggregate calibration. Intercept-only recalibration is retained as an alternative for portfolio-level sensitivity analysis.

#### Validation and Robustness

The recalibration analysis includes:

- Five-fold stratified cross-validation within the 2021 sample.
- 200 bootstrap replicates.
- Calibration reliability curves.
- Calibration slope and intercept diagnostics.
- Segment-level evaluation by FICO, interest rate, origination quarter, and risk decile.

| Method | Predicted/actual ratio | Bootstrap 95% CI |
| --- | ---: | ---: |
| Original 2018 Platt | 0.561 | 0.547–0.576 |
| 2021 Intercept-only | 0.969 | 0.843–1.103 |
| 2021 Platt | 0.909 | 0.778–1.068 |

Both alternative methods improve aggregate calibration error and log loss in the paired bootstrap comparisons. The Brier score improvement for 2021 Platt is inconclusive, while intercept-only slightly worsens the Brier score.

![PD calibration reliability curve](docs/pd_calibration/results/reliability_curve.png)

#### Expected Credit Loss Impact

The existing June 2023 acquisition-month portfolio was evaluated using the alternative PD calibrators while holding LGD, EAD, liquidation probability, and stress assumptions constant.

| Scenario | Original 2018 Platt | 2021 Intercept-only | 2021 Platt |
| --- | ---: | ---: | ---: |
| Baseline | $8.25M | $14.21M | $12.75M |
| Adverse | $32.28M | $55.58M | $49.99M |
| Severe | $91.18M | $157.03M | $141.54M |

The 2021 Platt recalibration increases baseline expected credit loss by approximately 54.46%, demonstrating the financial sensitivity of ECL estimates to PD calibration.

These results are model-based estimates rather than validation against realized portfolio losses.

#### Implementation and Reproducibility

The recalibration investigation is implemented separately from the original modeling pipeline.

| Script | Purpose |
| --- | --- |
| `src/pd_calibration_analysis.py` | Initial calibration diagnostics |
| `src/pd_historical_calibration.py` | Historical calibration and population drift analysis |
| `src/pd_sample_recalibration.py` | 2021 sample preparation and temporal recalibration |
| `src/pd_recalibration_validation.py` | Cross-validation, bootstrap analysis, segment diagnostics, and ECL comparison |

With the original modeling data, trained estimators, baseline predictions, and portfolio outputs available, place the Freddie Mac sample archive at `data/raw/sample_2021.zip`.

Run the following commands from the repository root:

```bash
python -m src.pd_calibration_analysis
python -m src.pd_historical_calibration
python -m src.pd_sample_recalibration
python -m src.pd_recalibration_validation
```

Aggregate results, calibration parameters, source manifest, and reliability plots are available in [docs/pd_calibration/results/](docs/pd_calibration/results/).

Raw datasets and loan-level modeling files are excluded from the Git submission.

#### Limitations

- The 2021 calibration sample contains only 173 observed events.
- Rate-spread features use sample-based month and loan-term medians.
- Residual underprediction remains among lower-FICO borrowers, while higher-FICO segments can be overpredicted.
- The 2021 cross-validation is within-vintage rather than independent temporal validation.
- Bootstrap intervals are conditional on the frozen model and do not capture macroeconomic or vintage-level uncertainty.
- The 2023 test population was previously examined; the reported improvements are retrospective.
- ECL comparisons preserve the assumptions and limitations of the original LGD and EAD framework.

The original XGBoost model, 2018 calibrator, and default modeling pipeline remain unchanged. The 2021 recalibration is a separate experimental extension pending team approval and independent temporal validation.

#### Software Validation

The existing project test suite passed all 76 tests after the recalibration analyses were completed. Dedicated tests for the new calibration extension remain recommended before integration into the default pipeline.

The LGD revision adds mortgage-insurance percentage and removes `default_year`.
Gross loss and LTV have a positive correlation of 0.061, whereas net severity
and LTV remain negative at -0.166 because MI recoveries are embedded in net
loss. With MI included, the conditional current-LTV coefficient turns positive
at `+0.0368`. ECL now uses `PD × P(liquidation | default) × conditional severity
× UPB`. Development `p_liq` is 10.93%; the 2008 crisis `p_liq` is 42.26%.

At the 2023-06 portfolio date, selected XGBoost baseline 12-month ECL is
`0.0269%` of UPB, rising to `0.1052%` under adverse and `0.2971%` under severe.
The development `p_liq` is a lower-bound assumption because its outcome window
is short and overlaps the pandemic foreclosure pause.

For model development, transfer the repository and **`data/modeling/`**, retaining their relative paths. The data are excluded from Git, so cloning the code alone does not include the training tables. The full `data/processed/full_population/` directory is needed to run every inspection cell or study monthly histories. Add `data/raw_full/` for complete reproduction. Source documentation and integrity manifests are in `data/reference/`. Follow Freddie Mac's access and usage terms when arranging access for collaborators; no upload or external sharing has been performed here.

```python
import json
from pathlib import Path
import pandas as pd

root = Path('.')  # repository root
folder = root / 'data/modeling'
contract = json.loads((folder / 'modeling_contract.json').read_text())
features, target = contract['feature_columns'], contract['target']
train = pd.read_parquet(folder / 'pd/train.parquet')
X_train, y_train = train[features], train[target].astype('int8')
validation = pd.read_parquet(folder / 'pd/validation.parquet')
X_validation, y_validation = validation[features], validation[target]
# calibration.parquet is reserved for fitting probability calibration.
# test.parquet is held out until model/preprocessing/calibration are frozen.
```

Use the explicit feature list: do not select every column except the target. Loan ID, date, cohort and refinance linkage are metadata. Future loss, termination, follow-up and event-date fields must never be predictors. Fit imputation, scaling, encoding, feature selection and any resampling only on training data. Missing values and original class prevalence are preserved. String codes, including postal prefixes, are categorical; some fields can be constant or entirely missing in a vintage. Choose an appropriate training-only policy for these fields.

## Target, exclusions and partitions

The prediction point is the **first observed performance reporting month**, which can be later than origination. This supports an acquisition-time assessment, not an application-time decision. Entry requires current delinquency status, positive UPB, no termination and no detected value-quality issue in the origination or baseline record.

`serious_delinquency_12m` is 1 for numeric delinquency of at least three months or REO acquisition (`RA`) during calendar months t+1 through t+12, up to the first observed termination. It is 0 only if all 12 months are observed, all delinquency statuses are known, and no event occurs. It is a research default proxy; a 90-day delinquency can cure.

Early payoff, sale/other exit, incomplete history, unknown status and administrative censoring retain a NULL label. Ineligible entry records also retain NULL labels. All source loans remain in `features/` and `outcomes/`; eligible labeled examples alone enter `pd/`. Excluding censored loans can bias estimated PD. Compare exclusion rates by cohort and consider survival/competing-risk modeling before applying results to the entire portfolio. Payoff is not silently treated as nondefault.

| Partition | Rule | Intended use |
|---|---|---|
| Train | Identifier vintage 2008; horizon ends before 2018 | Fit model/preprocessing |
| Validation | Identifier vintage 2018; first observed month before July 2018 | Choose settings |
| Calibration | Remaining 2018 entries; horizon ends before 2023 | Fit probability calibration |
| Test | Identifier vintage 2023; complete administrative horizon by June 2026 | Final out-of-time evaluation |

The 2018 partitions are retrospective development subsets; their outcome windows can overlap. All development label horizons precede test entry. This is not a deployment claim for 2018. Later loans with a disclosed HARP predecessor in another split are excluded from ready modeling tables. Undisclosed repeat borrowers cannot be identified. The final contract and invariant results are in `data/modeling/modeling_contract.json`.

## LGD, EAD and economic stress

`data/modeling/lgd_ead_outcomes.parquet` contains separate future outcomes for loans ever observed seriously delinquent. `use_for_lgd` selects eligible 12-month events with a resolved credit disposition (codes 02/03/09), disclosed actual loss and positive observed EAD, respecting resolution-date cutoffs for development partitions. Inspect the availability summary before fitting: this subset is much smaller and selected by observable resolution.

Observed EAD is positive UPB in the first serious-delinquency month, otherwise an explicitly marked immediately preceding calendar-month proxy. The observed loss fraction is signed `actual_loss / observed_ead`. Negative fractions and values above 1 remain intact. Missing loss/recovery is not zero, and unresolved defaults do not have measured zero LGD. The first delinquency can cure before a later disposition, so these outcomes do not isolate a single default episode. Full histories are available to refine episode definitions. Recovery information from a retrospectively corrected release is not proof that it was available in real time.

Expected loss later requires a calibrated PD and consistent LGD/EAD estimates or explicit assumptions. Original/current balance is not automatically future EAD. Recession scenarios, macroeconomic joins, recovery sensitivity, discounting and accounting ECL adjustments are modeling work and are not estimated by this cleaning pipeline. Keep macro series aligned to their historical release dates if they become predictors.

## Quality, provenance and reproduction

The July 2026 schema has 31 origination and 35 monthly fields. Every physical raw line is checked for width. Field-specific missing codes are converted without treating real zero as missing. Delinquency 99 is valid; XX is unavailable. Dates use actual calendar months because reported loan age can reset after modification. Original loss/recovery signs are preserved.

The pipeline retains all rows, requires unique origination and loan-month keys, and checks linkage both ways. Value violations are flagged and reported instead of deleting whole loans. Source row numbers and member names link cleaned data to the original archives. A source-quarter/identifier-quarter disagreement is reported separately; partition assignment uses the identifier vintage, with unmatched years excluded from ready tables.

Download access requires free registration/sign-in at [Freddie Mac Clarity](https://claritydownload.fmapps.freddiemac.com/CRT/). Select **Standard full data** for 2008, 2018 and 2023, preserving filenames `historical_data_YYYY.zip` in `data/raw_full/`. Do not unzip. Use the same release for every year. The downloaded archives' SHA-256 hashes, sizes, source and date are in `data/reference/full_download_manifest.json`.

```bash
.venv/bin/python -m src.full_population --root . --years 2008 2018 2023 --workers 2
.venv/bin/python -m src.modeling_data --root .
.venv/bin/python scripts/verify_handoff.py
.venv/bin/python -m pytest -q
```

Full ingestion resumes completed quarters only after matching source/code identity and output file sizes. It uses two bounded workers, compressed shards and bounded DuckDB scratch space. Modeling refuses to overwrite an existing completed output; preserve or deliberately remove that output before an intentional rebuild. A new release or code change must not silently reuse an older cleaned dataset. Integrity verification compares delivered bytes and SHA-256 checksums; it will intentionally report changes after a different rebuild. `scripts/verify_handoff.py --modeling-only` checks only the portable modeling folder. `--create` records a new manifest after a deliberate, validated rebuild.

| Path | Contents |
|---|---|
| `notebooks/02_modeling_data_handoff.ipynb` | Executed full-data inspection and loading examples |
| `notebooks/01_data_cleaning_inspection.ipynb` | Earlier sample cleaning/inspection, retained as exploratory history |
| `src/freddie_cleaning.py` | Schema and missing-value/range/category rules |
| `src/full_population.py` | Nested-ZIP ingestion, storage bounds and per-quarter audits |
| `src/modeling_data.py` | Calendar labels, partitions, future loss outcomes and contract |
| `data/raw_full/` | Three original full annual ZIPs |
| `data/processed/full_population/YYYYQn/` | Typed origination/monthly Parquet, coverage, missingness, audit and receipt |
| `data/modeling/pd/` | Train, validation, calibration and test Parquet |
| `data/modeling/features/`, `outcomes/` | Every loan's baseline features and separate label/censoring information |
| `data/modeling/lgd_ead_outcomes.parquet` | Future loss/exposure observations, eligibility and explicit proxies |
| `data/modeling/summaries/` | Partition counts, censoring, loss availability and inspection figure |
| `data/reference/` | Official documentation, archive provenance and handoff integrity |

Official sources: [Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), [General User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf), [File Layout](https://www.freddiemac.com/fmac-resources/research/pdf/file_layout_july_2026.xlsx), [File Headers](https://www.freddiemac.com/fmac-resources/research/docs/file_headers_july_2026.zip), [Release Notes](https://www.freddiemac.com/fmac-resources/research/pdf/release_notes.pdf).
