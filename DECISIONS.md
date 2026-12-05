# Modeling decisions

This file records choices that affect the credit-risk estimates. Data files are
not tracked in Git. The model-ready handoff was extracted from
`~/Downloads/data_files.zip`.

- **Data source:** Freddie Mac SFLLD Release 48, Standard full annual archives
  for 2008, 2018 and 2023, all four quarters in each year. The three selected
  years provide a crisis period, a later development period and an out-of-time
  test period. They are not a representative sample of all Freddie Mac loans.
- **Prediction point:** first observed monthly performance record with current
  delinquency status, positive UPB, no termination and no detected value
  violation. This is an acquisition/servicing snapshot, not an application-time
  decision.
- **Target:** serious delinquency in calendar months t+1 through t+12, where
  serious means numeric delinquency of at least 3 months or REO acquisition.
  The target is 0 only after 12 distinct months with known status and no event.
  Censored and incomplete histories remain unlabeled.
- **Splits:** 2008 for training, H1 2018 for validation, remaining mature 2018
  observations for calibration, and 2023 for final testing. The test set is not
  used for fitting, early stopping, feature selection or calibrator selection.
- **Refinance leakage:** later loans with a disclosed pre-HARP predecessor in a
  different split are excluded. Undisclosed repeat borrowers remain a residual
  limitation.
- **COVID treatment:** COVID is absent from the 2023 test outcome window. It can
  affect 2018 calibration observations. Borrower-assistance fields are not used
  as predictors, and the 90-day-delinquency proxy remains unchanged. This is
  reported as a calibration limitation rather than applied inconsistently.
- **PD models:** L2 logistic regression and XGBoost are trained in two feature
  variants. A uses the original contract feature set. B replaces note-rate
  levels with rates minus the same-month, same-original-term median and removes
  state, postal code and anchor month. B's group medians use predictor-only
  information and no labels. Preprocessing, category levels and tuning remain
  training-only; calibration candidates are fit on the early calibration split
  and selected on its later portion.
- **PD A/B decision:** XGBoost B raises test AUC from 0.7222 to 0.7441, lowers
  Brier from 0.00672 to 0.00632, and moves `pred_over_actual` from 1.91 to 0.56.
  Variant choice uses only validation/calibration: B improves validation AUC
  and reduces mean development calibration error. Logistic B loses too much
  development discrimination, so logistic remains on A. The 2023 test metrics
  are reported after selection and are not used to fit or choose the model.
- **Macro variables:** the supplied handoff has no macro series. The PD models
  therefore contain loan and servicing-snapshot variables only. Stress testing
  uses explicit PD multipliers and recovery haircuts, not claimed macro paths.
- **LGD:** only resolved credit dispositions with positive observed EAD and
  disclosed loss are eligible. Conditional severity is fit on development
  splits, never on test. Current LTV is a static proxy using observed EAD and
  original property value because no state HPI series was supplied.
  `default_year` is removed and `mortgage_insurance_percentage` is added.
- **LGD MI finding:** net loss and LTV correlate at -0.166, but gross loss after
  adding back MI recoveries and LTV correlate at +0.061. The MI percentage is
  therefore included, and the conditional current-LTV Ridge coefficient turns
  positive at +0.0368. Raw observed loss fractions remain untouched.
- **p_liq:** liquidation probability is the share of candidate 12-month default
  events with a resolved 02/03/09 disposition and positive observed EAD. The
  development estimate (2018 validation plus calibration) is 10.93% from 319
  liquidations among 2,919 events. The 2008 crisis estimate is 42.26% from 7,156
  liquidations among 16,933 events. Development p_liq is a lower bound because
  its resolution window is short and overlaps the pandemic foreclosure pause.
- **ECL:** 12-month expected credit loss is
  `PD * p_liq * conditional_severity * EAD`, without discounting or lifetime
  staging. EAD is the snapshot UPB. This is not CECL or IFRS 9 lifetime ECL.
- **Stress:** baseline uses development p_liq, adverse uses the midpoint p_liq
  (26.59%), and severe uses crisis p_liq (42.26%). Scenarios also multiply PD
  and apply recovery haircuts. Scenario probabilities remain assumptions.
- **Source validation:** the nested 2008 sample has 31 origination and 35
  performance fields. All 2,459,811 performance rows were width-checked.
  Among 02/03/09 resolutions, 96.97% of disclosed actual losses are positive,
  so Release 48 losses are not flipped. This differs from the old negative-sign
  legacy assumption in the earlier plan.
- **Out-of-time calibration finding:** selected XGBoost B predicts a 0.357%
  mean 12-month PD on 2023 test loans versus a 0.637% observed event rate
  (`pred_over_actual = 0.56`). The direction has flipped from overprediction to
  underprediction. Ranking is stronger (AUC 0.744), but a newer-period
  recalibration is still required before probability-level use.
- **Before/after comparison:** old XGBoost A had AUC 0.722, pred/actual 1.91,
  current-LTV coefficient -0.053, and baseline ECL rate 0.351%. Selected
  XGBoost B has AUC 0.744, pred/actual 0.56, current-LTV coefficient +0.037,
  and baseline ECL rate 0.0269%.
- **Back-test limitation:** selected expected defaults are 0.56 times observed
  test defaults. Only 328 test defaults have resolved disclosed losses, so the
  loss comparison is incomplete and is not presented as a cash-flow validation.


## Temporal PD Recalibration Decision

**Status:** Recommended experimental extension, pending team approval.

**Problem:** The selected Variant B XGBoost model underpredicts
the 2023 observed serious-delinquency rate by approximately 43.91%.

**Decision:** Recommend Platt recalibration using the full Freddie Mac
2021 eligible population while retaining the frozen XGBoost estimator.

**Evidence:**

- Sample-based calibration: 43,676 loans and 173 events.
- Full-data calibration: 3,619,888 loans and 15,274 events.
- Full-data calibration dataset compressed to approximately 43 MiB.
- Predicted-to-observed ratio improved from 0.5609 to 1.0080.
- Absolute aggregate calibration error reduced by approximately 98.17%.
- ROC AUC preserved at 0.7441.
- Weighted calibration error improved across FICO, interest-rate,
  origination-quarter, and risk-decile groupings.
- Full-data Platt predicted-to-observed ratio 95% interval:
  0.9764–1.0377.
- Baseline ECL increased from $8.25M to $14.33M under unchanged
  LGD, EAD, and scenario assumptions.

**Alternatives retained:**

- Original 2018 Platt calibration as the baseline.
- Sample-based 2021 Platt and intercept-only recalibration.
- Full-data 2021 intercept-only recalibration.

**Trade-offs and limitations:**

Full-data Platt provides the closest aggregate calibration, but
sample-based Platt has marginally better Brier score, log loss,
and calibration slope. Residual segment-level errors remain.
The full-data Brier score slightly worsens relative to the baseline.

The 2023 evaluation is retrospective. Uncertainty estimates are
conditional on the frozen model and calculated rate medians and do
not capture macroeconomic or vintage-level uncertainty.

**Implementation:**

Preserve the original training partitions, XGBoost estimator,
LGD model, and default modeling pipeline. Maintain the recalibration
implementation as a separate extension until team approval.

Keep loan-level datasets outside Git and retain aggregate results,
fitted parameters, provenance manifests, and reproducible scripts.

See README.md and docs/pd_calibration/full_results/ for details.
