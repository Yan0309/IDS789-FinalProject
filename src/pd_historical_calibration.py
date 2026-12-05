
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.credit_model import (
    PlattCalibrator,
    _predict_xgb,
    add_rate_spread,
)


OUTPUT = Path("reports/tables")
BOOTSTRAPS = 500
RANDOM_SEED = 42


def fit_platt(raw, labels):
    raw = np.clip(np.asarray(raw, dtype=float), 1e-8, 1 - 1e-8)
    logits = np.log(raw / (1 - raw))

    model = LogisticRegression(C=1e6, solver="lbfgs")
    model.fit(logits.reshape(-1, 1), labels)

    return PlattCalibrator(
        coefficient=float(model.coef_[0, 0]),
        intercept=float(model.intercept_[0]),
    )


def metrics(y, probabilities):
    probabilities = np.clip(
        np.asarray(probabilities, dtype=float), 1e-8, 1 - 1e-8
    )

    return {
        "actual_default_rate": np.mean(y),
        "mean_predicted_pd": np.mean(probabilities),
        "pd_to_actual_ratio": np.mean(probabilities) / np.mean(y),
        "brier_score": brier_score_loss(y, probabilities),
        "log_loss": log_loss(y, probabilities, labels=[0, 1]),
    }


def bootstrap_metrics(y, probabilities, rng):
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    metric_names = list(metrics(y, probabilities).keys())
    estimates = {name: [] for name in metric_names}

    for _ in range(BOOTSTRAPS):
        indices = rng.integers(0, len(y), size=len(y))
        result = metrics(y[indices], probabilities[indices])

        for name in metric_names:
            estimates[name].append(result[name])

    result = metrics(y, probabilities)

    rows = []
    for name, value in result.items():
        rows.append({
            "metric": name,
            "estimate": value,
            "ci_95_lower": np.percentile(estimates[name], 2.5),
            "ci_95_upper": np.percentile(estimates[name], 97.5),
        })

    return pd.DataFrame(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    print("\nPD CALIBRATION INVESTIGATION")
    print("=" * 65)

    # --------------------------------------------------
    # 1. Fit historical Platt calibrator using 2018 only
    # --------------------------------------------------
    cal = pd.read_parquet("data/modeling/pd/calibration.parquet")
    cal["as_of_date"] = pd.to_datetime(cal["as_of_date"])

    data_2018 = cal[cal["as_of_date"].dt.year == 2018].copy()
    data_2019 = cal[cal["as_of_date"].dt.year == 2019].copy()

    data_2018 = add_rate_spread(data_2018)
    data_2019 = add_rate_spread(data_2019)

    bundle = joblib.load("models/pd/variants/B/xgboost.joblib")

    model = bundle["model"]
    features = bundle["features"]
    levels = bundle["levels"]
    numeric = bundle["numeric"]
    categorical = bundle["categorical"]

    raw_2018 = _predict_xgb(
        model, levels, data_2018, features, numeric, categorical
    )
    raw_2019 = _predict_xgb(
        model, levels, data_2019, features, numeric, categorical
    )

    target = "serious_delinquency_12m"
    y_2018 = data_2018[target].astype(int).to_numpy()
    y_2019 = data_2019[target].astype(int).to_numpy()

    historical_calibrator = fit_platt(raw_2018, y_2018)
    historical_2019 = historical_calibrator.predict(raw_2019)

    # Existing project calibrator (descriptive comparison only)
    existing_calibrator = bundle["calibrator"]
    existing_2019 = existing_calibrator.predict(raw_2019)

    # --------------------------------------------------
    # 2. Historical 2019 evaluation
    # --------------------------------------------------
    historical_results = []

    for name, predictions in {
        "Raw XGBoost": raw_2019,
        "Existing project calibration": existing_2019,
        "2018-fitted Platt": historical_2019,
    }.items():
        row = metrics(y_2019, predictions)
        row["method"] = name
        historical_results.append(row)

    historical_df = pd.DataFrame(historical_results)
    historical_df.to_csv(
        OUTPUT / "pd_historical_calibration.csv", index=False
    )

    print("\n2019 HISTORICAL EVALUATION")
    print(historical_df.to_string(index=False))

    # Bootstrap intervals for the genuine 2018-fitted holdout result
    historical_ci = bootstrap_metrics(y_2019, historical_2019, rng)
    historical_ci.to_csv(
        OUTPUT / "pd_historical_bootstrap_ci.csv", index=False
    )

    # --------------------------------------------------
    # 3. Evaluate on existing 2023-2025 test predictions
    # --------------------------------------------------
    test = pd.read_parquet("reports/tables/test_predictions.parquet")

    y_test = test[target].astype(int).to_numpy()
    raw_test = test["B_xgboost_raw"].to_numpy()
    existing_test = test["B_xgboost_calibrated"].to_numpy()
    historical_test = historical_calibrator.predict(raw_test)

    test_results = []

    for name, predictions in {
        "Raw XGBoost": raw_test,
        "Existing project calibration": existing_test,
        "2018-fitted Platt": historical_test,
    }.items():
        row = metrics(y_test, predictions)
        row["method"] = name
        test_results.append(row)

    test_df = pd.DataFrame(test_results)
    test_df.to_csv(OUTPUT / "pd_final_test_comparison.csv", index=False)

    print("\n2023-2025 TEST EVALUATION")
    print(test_df.to_string(index=False))

    # Bootstrap intervals for each test method
    test_ci = []

    for name, predictions in {
        "Raw XGBoost": raw_test,
        "Existing project calibration": existing_test,
        "2018-fitted Platt": historical_test,
    }.items():
        ci = bootstrap_metrics(y_test, predictions, rng)
        ci.insert(0, "method", name)
        test_ci.append(ci)

    pd.concat(test_ci, ignore_index=True).to_csv(
        OUTPUT / "pd_test_bootstrap_ci.csv", index=False
    )

    # --------------------------------------------------
    # 4. Population drift comparison
    # --------------------------------------------------
    features_to_compare = [
        "classic_fico",
        "original_dti",
        "original_ltv",
        "original_upb",
        "original_interest_rate",
    ]

    population_rows = []

    for feature in features_to_compare:
        historical_values = pd.to_numeric(
            data_2018[feature], errors="coerce"
        )
        test_values = pd.to_numeric(
            test[feature], errors="coerce"
        )

        lower = historical_values.min()
        upper = historical_values.max()

        population_rows.append({
            "feature": feature,
            "2018_mean": historical_values.mean(),
            "test_mean": test_values.mean(),
            "2018_median": historical_values.median(),
            "test_median": test_values.median(),
            "2018_missing_pct": historical_values.isna().mean() * 100,
            "test_missing_pct": test_values.isna().mean() * 100,
            "2018_min": lower,
            "2018_max": upper,
            "test_outside_2018_range_pct": (
                ((test_values < lower) | (test_values > upper))
                .mean() * 100
            ),
        })

    population_df = pd.DataFrame(population_rows)
    population_df.to_csv(
        OUTPUT / "pd_population_drift_2018_vs_test.csv", index=False
    )

    print("\nPOPULATION DRIFT")
    print(population_df.to_string(index=False))

    print("\n" + "=" * 65)
    print("INVESTIGATION COMPLETE")
    print(f"Results saved in: {OUTPUT}")


if __name__ == "__main__":
    main()
