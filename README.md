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

The selected Variant B XGBoost model achieves an out-of-time ROC AUC of 0.7441 but substantially underpredicts the 2023 observed serious-delinquency rate. The original 2018 Platt calibration produces a predicted-to-observed ratio of 0.5609, representing approximately 44% underprediction.

To address this limitation, we conducted:

- Historical calibration diagnostics.
- Population and feature drift analysis.
- Sample-based temporal recalibration.
- Full-population temporal recalibration.
- Statistical and segment-level validation.
- ECL and stress scenario impact analysis.

The objective is to improve probability estimation while preserving the original model's discrimination and chronological data partitions.

#### Additional 2021 Calibration Data

The Freddie Mac 2021 Standard annual sample and full annual dataset were introduced as separate calibration experiments.

| Description | 2021 Sample | 2021 Full Data |
| --- | ---: | ---: |
| Eligible labeled loans | 43,676 | 3,619,888 |
| Observed serious-delinquency events | 173 | 15,274 |
| Observed event rate | 0.3961% | 0.4219% |

The full 2021 dataset provides approximately 83 times more eligible loans and 88 times more observed events than the sample-based experiment.

The original cleaning rules, feature definitions, entry eligibility requirements, and 12-month serious-delinquency target were retained. Calibration outcome windows end before January 2023.

The original training, validation, calibration, and test partitions remain unchanged. The trained Variant B XGBoost estimator was frozen throughout both experiments.

The sample and full datasets were evaluated separately rather than pooled because their loan populations may overlap.

#### Storage-Efficient Full-Data Processing

The original 2021 annual archive occupies approximately 3.2 GiB. To accommodate limited storage, the dataset was processed using:

- Direct reading of nested quarterly ZIP archives.
- Chunk-based origination and performance processing.
- Quarterly temporary Parquet files.
- Storage-budget checks.
- Retention of necessary baseline predictors and outcome history.
- Calendar-based 12-month target construction.
- Removal of temporary processing files.
- Zstandard-compressed Parquet output.

The resulting calibration dataset contains one row per eligible labeled loan.

| Dataset | Size |
| --- | ---: |
| Original compressed 2021 archive | Approximately 3.2 GiB |
| Compact calibration Parquet | 43 MiB |
| Approximate storage reduction | 98.7% |

The compact dataset is stored locally at:

`data/recalibration_2021/calibration_2021.parquet`

Rate-spread features for the full-data experiment use month and loan-term medians calculated across the eligible 2021 population.

Loan-level datasets remain outside Git, consistent with the existing project data-management approach and applicable Freddie Mac data usage terms.

#### Calibration Methods

Two alternative calibration methods were evaluated using both the sample and full 2021 datasets:

- **Intercept-only recalibration:** Adjusts the existing calibrated PD log-odds while preserving the original calibration slope.
- **Platt recalibration:** Re-estimates the calibration intercept and slope using raw XGBoost predictions and observed 2021 outcomes.

Neither method retrains the underlying XGBoost estimator or uses 2023 outcome labels for fitting.

#### Retrospective Test Results

Evaluation uses the existing 2023 vintage test population of 871,192 eligible loans and 5,549 observed serious-delinquency events.

| Metric | Original 2018 Platt | Sample 2021 Intercept-only | Sample 2021 Platt | Full 2021 Intercept-only | Full 2021 Platt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actual event rate | 0.6369% | 0.6369% | 0.6369% | 0.6369% | 0.6369% |
| Mean predicted PD | 0.3572% | 0.6174% | 0.5792% | 0.6715% | 0.6421% |
| Expected events | 3,112 | 5,379 | 5,046 | 5,850 | 5,594 |
| Predicted/actual ratio | 0.5609 | 0.9693 | 0.9094 | 1.0543 | 1.0080 |
| Absolute relative prediction error | 43.91% | 3.07% | 9.06% | 5.43% | 0.80% |
| Brier score | 0.006316 | 0.006329 | 0.006312 | 0.006336 | 0.006320 |
| Log loss | 0.037676 | 0.036780 | 0.036645 | 0.036786 | 0.036658 |
| Calibration slope | 0.7652 | 0.7647 | 0.9408 | 0.7628 | 0.8264 |
| ROC AUC | 0.7441 | 0.7441 | 0.7441 | 0.7441 | 0.7441 |

Full-2021 Platt recalibration reduces absolute aggregate prediction error from 43.91% to 0.80%, representing an approximately 98.17% reduction.

The original calibrator underestimates the observed event count by approximately 2,437 events, whereas the full-2021 Platt calibrator overestimates it by approximately 45 events.

The model's discrimination remains unchanged.

#### Cross-Validation

Five-fold stratified loan-level cross-validation was performed on the full 2021 calibration population.

| Metric | Original 2018 Platt | Full 2021 Intercept-only | Full 2021 Platt |
| --- | ---: | ---: | ---: |
| Observed events | 15,274 | 15,274 | 15,274 |
| Expected events | 8,085 | 15,274 | 15,317 |
| Predicted/actual ratio | 0.5293 | 1.0000 | 1.0028 |
| Brier score | 0.004193 | 0.004192 | 0.004189 |
| Log loss | 0.026483 | 0.025779 | 0.025767 |
| ROC AUC | 0.746444 | 0.746444 | 0.746391 |

The cross-validation results support the stability of the full-data calibration methods within the 2021 population.

This is within-vintage validation rather than independent temporal validation. Frozen model scores and eligible-population rate medians are held fixed across folds.

#### Segment-Level Calibration

Calibration was evaluated across FICO bands, interest-rate bands, origination quarters, and risk deciles.

The following table reports loan-count-weighted absolute calibration error in basis points. Lower values indicate better calibration.

| Grouping | Original 2018 Platt | Full 2021 Intercept-only | Full 2021 Platt |
| --- | ---: | ---: | ---: |
| FICO | 28.57 | 22.26 | 22.47 |
| Interest rate | 27.99 | 19.10 | 15.80 |
| Origination quarter | 27.97 | 6.91 | 6.24 |
| Risk decile | 28.61 | 27.38 | 24.64 |

Full-2021 Platt improves weighted calibration error across all four groupings relative to the original calibrator.

The corresponding reductions are approximately:

- FICO: 21.4%.
- Interest rate: 43.5%.
- Origination quarter: 77.7%.
- Risk decile: 13.9%.

Residual segment-level calibration errors remain. Improvements in aggregate calibration do not imply that every borrower segment is accurately calibrated.

![Full-data PD calibration reliability curve](docs/pd_calibration/full_results/reliability_curve.png)

#### Statistical Uncertainty

The sample-based experiment uses 200 bootstrap replicates.

For the full-data experiment, computationally efficient uncertainty estimation combines joint robust sandwich-normal calibration-parameter draws with paired nonparametric test-loan bootstrap sampling.

A total of 200 uncertainty draws were evaluated.

| Method | Predicted/actual ratio | 95% uncertainty interval |
| --- | ---: | ---: |
| Original 2018 Platt | 0.5609 | 0.5468–0.5750 |
| Sample 2021 Intercept-only | 0.9693 | 0.8425–1.1030 |
| Sample 2021 Platt | 0.9094 | 0.7778–1.0680 |
| Full 2021 Intercept-only | 1.0543 | 1.0195–1.0825 |
| Full 2021 Platt | 1.0080 | 0.9764–1.0377 |

The full-2021 Platt method achieves a predicted-to-observed ratio close to one with a substantially narrower estimated uncertainty interval than the sample-based methods, although the uncertainty estimation procedures differ.

Paired uncertainty comparisons support improvements in aggregate calibration error and log loss relative to the original calibrator. However, both full-data methods produce a small increase in Brier score.

The uncertainty estimates are conditional on the frozen XGBoost model, calculated rate medians, and loan-level independence assumptions. They do not capture macroeconomic or vintage-level uncertainty.

#### Expected Credit Loss Impact

The existing June 2023 acquisition-month portfolio was evaluated using the alternative PD calibrators while holding LGD, EAD, liquidation probabilities, and stress scenario assumptions constant.

The existing ECL formulation is retained:

`ECL = PD × P(liquidation | default) × conditional severity × UPB`

| Scenario | Original 2018 Platt | Sample 2021 Intercept-only | Sample 2021 Platt | Full 2021 Intercept-only | Full 2021 Platt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | $8.25M | $14.21M | $12.75M | $15.44M | $14.33M |
| Adverse | $32.28M | $55.58M | $49.99M | $60.40M | $56.14M |
| Severe | $91.18M | $157.03M | $141.54M | $170.67M | $158.86M |

For the recommended full-2021 Platt calibrator:

| Scenario | ECL as % of UPB | Increase relative to original |
| --- | ---: | ---: |
| Baseline | 0.0467% | 73.62% |
| Adverse | 0.1829% | 73.95% |
| Severe | 0.5176% | 74.23% |

These comparisons demonstrate the financial sensitivity of estimated portfolio losses to PD calibration.

The results are model-based expected loss estimates, not validation against realized portfolio losses.

#### Recommended Calibration Method

Full-2021 Platt recalibration is recommended as the primary experimental calibration candidate for portfolio-level probability estimation and ECL analysis because it:

- Uses 3,619,888 eligible loans and 15,274 observed events.
- Reduces aggregate relative prediction error by approximately 98.17%.
- Produces a predicted-to-observed ratio of 1.0080.
- Achieves a 95% uncertainty interval containing one.
- Improves weighted calibration error across all four segment groupings.
- Improves log loss relative to the original calibrator.
- Preserves the original XGBoost model's ROC AUC.

The sample-based Platt method achieves marginally better Brier score, log loss, and calibration slope on the retrospective test. Therefore, the full-data recommendation is based primarily on aggregate portfolio calibration, calibration-population coverage, and reduced estimated parameter uncertainty rather than superiority on every evaluation metric.

The original 2018 calibrator is retained as a baseline. Both sample-based experiments and the full-data intercept-only method are retained for comparison and sensitivity analysis.

#### Implementation and Reproducibility

The temporal recalibration investigation is implemented separately from the original modeling pipeline.

| Script | Purpose |
| --- | --- |
| `src/pd_calibration_analysis.py` | Initial calibration diagnostics |
| `src/pd_historical_calibration.py` | Historical calibration and population drift analysis |
| `src/pd_sample_recalibration.py` | Sample-based temporal recalibration |
| `src/pd_recalibration_validation.py` | Sample-based statistical and financial validation |
| `src/pd_temporal_recalibration.py` | Storage-efficient full-data processing and Platt recalibration |
| `src/pd_full_recalibration_validation.py` | Full-data calibration comparison, statistical validation, and ECL analysis |

The original modeling data, trained estimators, baseline predictions, and portfolio outputs must be available before running these extensions.

Required source archives:

| Archive | Local path |
| --- | --- |
| 2021 Standard annual sample | `data/raw/sample_2021.zip` |
| 2021 Standard full annual archive | `data/raw_full/historical_data_2021.zip` |

Use matching Freddie Mac data releases across vintages.

Run the historical diagnostics:

```bash
python -m src.pd_calibration_analysis
python -m src.pd_historical_calibration
```

Run the sample-based experiment:

```bash
python -m src.pd_sample_recalibration
python -m src.pd_recalibration_validation
```

Run the full-data experiment:

```bash
python -u -m src.pd_temporal_recalibration
python -u -m src.pd_full_recalibration_validation
```

If the compact full-data calibration dataset and required saved calibration parameters already exist, the validation script can be run without reprocessing the original annual archive.

Preserve existing results before intentionally rerunning data-generation scripts. Do not use the original modeling pipeline's `--force` option unless replacement of existing model and report outputs is intended.

#### Results and Data Handoff

| Path | Contents |
| --- | --- |
| `docs/pd_calibration/results/` | Sample-based metrics, uncertainty estimates, calibration parameters, and figures |
| `docs/pd_calibration/full_results/` | Full-data metrics, uncertainty estimates, segment diagnostics, calibration parameters, and ECL comparisons |
| `data/recalibration_2021_sample/` | Local sample-based calibration data |
| `data/recalibration_2021/` | Local compact full-data calibration dataset |
| `reports/calibration_2021_sample/` | Sample recalibration outputs |
| `reports/calibration_2021/` | Full-data recalibration outputs |

The compact 43 MiB full-data calibration dataset supports a portable modeling handoff, subject to applicable data access and usage permissions.

Raw archives and loan-level Parquet files are excluded from Git. Aggregate results, calibration coefficients, provenance manifests, scripts, and documentation are retained in the repository.

#### Limitations

- The 2023 test population was previously examined. The reported results are retrospective and do not constitute a new independent temporal test.
- Residual borrower-segment calibration errors remain despite improved aggregate calibration.
- The sample-based experiment contains only 173 observed events and uses sample-based rate medians.
- Full-data cross-validation holds frozen model scores and calculated eligible-population rate medians fixed.
- Loan-level uncertainty estimates do not capture macroeconomic or vintage-level variation.
- The target represents 12-month serious delinquency rather than an accounting or regulatory definition of default.
- Existing eligibility and censoring assumptions remain unchanged.
- ECL comparisons retain the assumptions and limitations of the original LGD, EAD, liquidation probability, and stress scenario framework.
- Improved aggregate calibration does not guarantee improved individual-loan probability accuracy.

Independent temporal validation is recommended before operational deployment.

#### Software Validation and Integration Status

The existing project test suite passed all 76 tests during the sample-based recalibration stage.

The full-data processing and validation scripts executed successfully, including five-fold cross-validation, 200 uncertainty draws, and ECL scenario comparisons.

The original XGBoost model, original 2018 calibrator, LGD model, and default modeling pipeline remain unchanged.

Full-2021 Platt recalibration is retained as the recommended experimental extension, pending final software testing and team approval for integration into the default pipeline.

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
