

import pandas as pd
from pathlib import Path

from src.credit_model import PlattCalibrator


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_FILE = (
    PROJECT_ROOT / "reports" / "tables" / "test_predictions.parquet"
)


def analyze_calibration_by_cohort():
    """Compare actual default rates and predicted PD by origination quarter."""

    df = pd.read_parquet(PREDICTIONS_FILE)

    # Focus on the selected Variant B XGBoost model
    results = []

    for cohort, group in df.groupby("source_cohort"):
        actual = group["serious_delinquency_12m"].mean()
        raw = group["xgboost_raw"].mean()
        calibrated = group["xgboost_calibrated"].mean()

        results.append({
            "origination_cohort": cohort,
            "rows": len(group),
            "unique_loans": group["loan_identifier"].nunique(),
            "actual_rate": actual,
            "raw_pd": raw,
            "calibrated_pd": calibrated,
            "calibrated_pd_to_actual": (
                calibrated / actual if actual > 0 else None
            ),
        })

    result = pd.DataFrame(results)

    print("\nCALIBRATION BY ORIGINATION QUARTER")
    print(result.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    ))

    # Check whether the dataset contains repeated loan observations
    print("\nDUPLICATE LOAN CHECK")
    print("Total rows:", len(df))
    print("Unique loans:", df["loan_identifier"].nunique())
    print(
        "Loans appearing more than once:",
        df["loan_identifier"].duplicated().sum()
    )

    # Save the results for teammates and project documentation
    output_file = (
        PROJECT_ROOT / "reports" / "tables" /
        "pd_calibration_by_cohort.csv"
    )

    result.to_csv(output_file, index=False)

    print("\nResults saved to:", output_file)


def compare_calibration_and_test_populations():
    """Compare borrower risk characteristics across calibration and test data."""

    calibration_file = (
        PROJECT_ROOT / "data" / "modeling" / "pd" / "calibration.parquet"
    )
    test_file = (
        PROJECT_ROOT / "reports" / "tables" / "test_predictions.parquet"
    )

    calibration = pd.read_parquet(calibration_file)
    test = pd.read_parquet(test_file)

    features = [
        "classic_fico",
        "original_ltv",
        "original_dti",
        "original_interest_rate",
    ]

    target = "serious_delinquency_12m"

    rows = []

    for name, df in [
        ("Calibration (2018)", calibration),
        ("Test (2023)", test),
    ]:
        for feature in features:
            rows.append({
                "dataset": name,
                "feature": feature,
                "mean": df[feature].mean(),
                "median": df[feature].median(),
                "missing_pct": df[feature].isna().mean() * 100,
            })

        rows.append({
            "dataset": name,
            "feature": "default_rate",
            "mean": df[target].mean(),
            "median": None,
            "missing_pct": df[target].isna().mean() * 100,
        })

    comparison = pd.DataFrame(rows)

    print("\nCALIBRATION VS TEST POPULATION")
    print(comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    output_file = (
        PROJECT_ROOT / "reports" / "tables" /
        "pd_population_comparison.csv"
    )

    comparison.to_csv(output_file, index=False)
    print("\nResults saved to:", output_file)


def analyze_calibration_by_fico():
    """Compare predicted and observed default rates across FICO groups."""

    test_file = (
        PROJECT_ROOT / "reports" / "tables" / "test_predictions.parquet"
    )

    df = pd.read_parquet(test_file)

    # Use the selected model: Variant B XGBoost
    raw_column = "B_xgboost_raw"
    calibrated_column = "B_xgboost_calibrated"

    # Create FICO score groups
    bins = [0, 650, 700, 750, 800, 900]
    labels = [
        "Below 650",
        "650-699",
        "700-749",
        "750-799",
        "800+",
    ]

    df["fico_group"] = pd.cut(
        df["classic_fico"],
        bins=bins,
        labels=labels,
        right=False,
    )

    # Calculate actual and predicted default rates
    results = (
        df.groupby("fico_group", observed=False)
        .agg(
            rows=("serious_delinquency_12m", "size"),
            actual_default_rate=("serious_delinquency_12m", "mean"),
            raw_pd=(raw_column, "mean"),
            calibrated_pd=(calibrated_column, "mean"),
        )
        .reset_index()
    )

    results["calibrated_pd_to_actual"] = (
        results["calibrated_pd"] / results["actual_default_rate"]
    )

    print("\nCALIBRATION BY FICO GROUP")
    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    output_file = (
        PROJECT_ROOT / "reports" / "tables" /
        "pd_calibration_by_fico.csv"
    )

    results.to_csv(output_file, index=False)

    print("\nResults saved to:", output_file)


def analyze_calibration_by_interest_rate():
    """Compare predicted and observed default rates across interest-rate groups."""

    test_file = (
        PROJECT_ROOT / "reports" / "tables" / "test_predictions.parquet"
    )

    df = pd.read_parquet(test_file)

    # Define original mortgage interest-rate groups
    bins = [0, 4, 5, 6, 7, 20]
    labels = [
        "Below 4%",
        "4-4.99%",
        "5-5.99%",
        "6-6.99%",
        "7%+",
    ]

    df["interest_rate_group"] = pd.cut(
        df["original_interest_rate"],
        bins=bins,
        labels=labels,
        right=False,
    )

    results = (
        df.groupby("interest_rate_group", observed=False)
        .agg(
            rows=("serious_delinquency_12m", "size"),
            actual_default_rate=("serious_delinquency_12m", "mean"),
            raw_pd=("B_xgboost_raw", "mean"),
            calibrated_pd=("B_xgboost_calibrated", "mean"),
        )
        .reset_index()
    )

    results["calibrated_pd_to_actual"] = (
        results["calibrated_pd"] / results["actual_default_rate"]
    )

    print("\nCALIBRATION BY ORIGINAL INTEREST RATE")
    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    output_file = (
        PROJECT_ROOT / "reports" / "tables" /
        "pd_calibration_by_interest_rate.csv"
    )

    results.to_csv(output_file, index=False)

    print("\nResults saved to:", output_file)





if __name__ == "__main__":
    analyze_calibration_by_cohort()
    compare_calibration_and_test_populations()
    analyze_calibration_by_fico()
    analyze_calibration_by_interest_rate()
