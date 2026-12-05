import numpy as np
import pytest
from scipy.special import expit

from src.pd_recalibration_validation import fit, predict, metrics
from src.pd_full_recalibration_validation import joint_covariance, uncertainty


@pytest.fixture
def calibration_data():
    rng = np.random.default_rng(789)
    raw = rng.normal(-3, 1, 5000)
    old = 0.8 * raw - 1
    y = rng.binomial(1, expit(1.1 * raw + 0.5))
    return y, raw, old, fit(y, raw, old)


def test_intercept_only_matches_observed_rate(calibration_data):
    y, raw, old, params = calibration_data
    p = predict(raw, old, params)
    assert p[:, 1].mean() == pytest.approx(y.mean(), abs=1e-10)


def test_platt_matches_observed_rate(calibration_data):
    y, raw, old, params = calibration_data
    assert params[1] > 0
    assert predict(raw, old, params)[:, 2].mean() == pytest.approx(
        y.mean(), abs=5e-4
    )


def test_predictions_preserve_baseline_and_ranking(calibration_data):
    y, raw, old, params = calibration_data
    p = predict(raw, old, params)

    np.testing.assert_allclose(p[:, 0], expit(old))
    assert np.all((p > 0) & (p < 1))

    for col in p.T:
        assert metrics(y, col)["roc_auc"] == pytest.approx(
            metrics(y, expit(raw))["roc_auc"]
        )


def test_expected_event_count_and_brier():
    m = metrics(np.array([0, 1]), np.array([0.2, 0.8]))

    assert m["expected_defaults"] == pytest.approx(1)
    assert m["pred_over_actual"] == pytest.approx(1)
    assert m["brier"] == pytest.approx(0.04)


def test_joint_covariance_is_valid(calibration_data):
    y, raw, old, params = calibration_data
    cov = joint_covariance(y, raw, old, params, chunk=1000)

    assert cov.shape == (3, 3)
    assert np.isfinite(cov).all()
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() >= -1e-12


def test_uncertainty_is_paired_and_reproducible(calibration_data):
    y, raw, old, params = calibration_data
    cov = joint_covariance(y, raw, old, params)

    draws, ci = uncertainty(y, raw, old, params, cov, n=5, seed=789)
    again, _ = uncertainty(y, raw, old, params, cov, n=5, seed=789)

    assert draws.equals(again)
    assert len(draws) == 15
    assert (draws.groupby("replicate").size() == 3).all()

    base = draws[draws.method.eq("2018 Platt")]
    assert (
        base[
            ["delta_abs_rate_error", "delta_brier", "delta_log_loss"]
        ] == 0
    ).all().all()

    assert (ci.lower_95 <= ci.upper_95).all()
