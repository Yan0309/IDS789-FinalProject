"""Separate 2021 sample-based PD recalibration; no production model changes.

Run from the repository root as python -m src.pd_sample_recalibration.
Requires the matching-release Standard annual sample ZIP data/raw/sample_2021.zip.
"""
from pathlib import Path
import tempfile
import json
import __main__
from zipfile import ZipFile
from scipy.optimize import brentq
from scipy.special import expit, logit

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.freddie_cleaning import clean_origination, clean_performance
from src.full_population import iter_member, sql_path, check_budget, sha256
from src.modeling_data import build_views, configure, copy_query, TARGET, FEATURES
from src.credit_model import PlattCalibrator, add_rate_spread, _predict_xgb

# Compatibility with joblib models originally saved by python -m src.credit_model.
__main__.PlattCalibrator = PlattCalibrator
ROOT = Path.cwd()
DATA = ROOT / 'data' / 'recalibration_2021_sample'
REPORT = ROOT / 'reports' / 'calibration_2021_sample'
CUTOFF = pd.Timestamp('2023-01-01')
P_COLS = ['loan_identifier', 'reporting_period', 'current_actual_upb',
          'current_interest_rate', 'loan_age', 'remaining_months_to_legal_maturity',
          'delinquency_months', 'zero_balance_code', 'data_quality_issue',
          'delinquency_status', 'serious_delinquency', 'actual_loss',
          'zero_balance_removal_upb', 'net_sales_proceeds', 'mi_recoveries',
          'non_mi_recoveries', 'total_expenses', 'delinquent_accrued_interest',
          'bankruptcy_cramdown_costs']
O_COLS = list(dict.fromkeys(['loan_identifier', 'origination_year', 'origination_quarter',
                            'data_quality_issue', 'pre_harp_loan_sequence_number',
                            'first_payment_date'] + [c for c in FEATURES if not c.startswith('baseline_')
                                                    and c not in ('months_since_first_payment', 'anchor_month')]))


def make_sample(archive, output, scratch):
    cohort = "2021 sample"
    for kind in ('origination', 'performance'):
        (scratch / kind).mkdir(parents=True)
    with ZipFile(archive) as z:
        names = {Path(n).name: n for n in z.namelist() if not n.endswith('/')}
        if 'sample_orig_2021.txt' not in names:
            raise ValueError('Missing sample_orig_2021.txt in sample ZIP')
        perf = [n for n in ('sample_perf_2021.txt', 'sample_svcg_2021.txt') if n in names]
        if len(perf) != 1:
            raise ValueError('Expected one 2021 sample performance file (perf or svcg)')
        members = {'origination': names['sample_orig_2021.txt'], 'performance': names[perf[0]]}
        for kind, prefix, cleaner, columns in (
            ('origination', 'orig', clean_origination, O_COLS),
            ('performance', 'perf', clean_performance, P_COLS),
        ):
            for i, raw in enumerate(iter_member(z, members[kind], kind)):
                if kind == 'performance':
                    # Only months before 2023 can contribute to this experiment.
                    period = raw['reporting_period'].str.strip()
                    raw = raw[period.str.fullmatch(r'\d{6}').fillna(False) & (period < '202301')].copy()
                    if raw.empty:
                        continue
                clean, _ = cleaner(raw)
                if kind == 'origination' and clean.origination_quarter.isna().any():
                    raise ValueError(f'Invalid origination key in {cohort}')
                if kind == 'performance':
                    clean = clean[clean.reporting_period.notna() & (clean.reporting_period < CUTOFF)]
                if clean.empty:
                    continue
                check_budget(ROOT, extra=150_000_000)
                clean[columns].to_parquet(scratch / kind / f'{i:06d}.parquet', index=False, compression='zstd')
    con = duckdb.connect()
    try:
        configure(con, ROOT, scratch / 'duckdb')
        for alias, kind in [('o', 'origination'), ('p', 'performance')]:
            con.execute(f'CREATE VIEW {alias} AS SELECT * FROM read_parquet({sql_path(scratch / kind / "*.parquet")})')
        for alias, keys in [('o', 'loan_identifier'), ('p', 'loan_identifier, reporting_period')]:
            duplicate = con.execute(f'SELECT count(*) FROM (SELECT {keys} FROM {alias} GROUP BY {keys} HAVING count(*) > 1)').fetchone()[0]
            if duplicate:
                raise ValueError(f'{cohort}: duplicate keys in {alias}')
        unmatched = con.execute('SELECT count(*) FROM p WHERE NOT EXISTS (SELECT 1 FROM o WHERE o.loan_identifier=p.loan_identifier)').fetchone()[0]
        if unmatched:
            raise ValueError(f'{cohort}: unmatched performance records')
        print('Sample origination rows:', con.execute('SELECT count(*) FROM o').fetchone()[0], flush=True)
        build_views(con)
        # Existing split contract excludes 2021, so use eligibility and outcome directly.
        copy_query(con, f'''SELECT f.*, t.{TARGET} FROM features f JOIN outcomes t USING (loan_identifier)
                     WHERE t.origination_year = 2021 AND t.eligible_at_entry
                     AND t.horizon_end < DATE '2023-01-01' AND t.{TARGET} IS NOT NULL''', output)
    finally:
        con.close()


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / 'calibration_2021.parquet'
    archive = ROOT / 'data/raw/sample_2021.zip'
    if not archive.is_file():
        raise FileNotFoundError(archive)
    source_hash = sha256(archive)
    print('Preparing 2021 annual sample', flush=True)
    with tempfile.TemporaryDirectory(prefix='stage-', dir=DATA) as tmp:
        stage = Path(tmp)
        scratch = stage / 'scratch'
        scratch.mkdir()
        sample_path = stage / 'sample.parquet'
        make_sample(archive, sample_path, scratch)
        frame = pd.read_parquet(sample_path)
        if not frame.loan_identifier.is_unique:
            raise ValueError('Duplicate loan IDs in 2021 sample')
        existing = pd.concat([pd.read_parquet(ROOT / 'data/modeling/pd' / f'{s}.parquet',
                                             columns=['loan_identifier', 'refinance_predecessor_id'])
                              for s in ('train', 'validation', 'calibration', 'test')], ignore_index=True)
        if frame.loan_identifier.isin(existing.loan_identifier).any():
            raise ValueError('2021 loan ID overlap with original partitions')
        linked = (frame.refinance_predecessor_id.isin(existing.loan_identifier) |
                  frame.loan_identifier.isin(existing.refinance_predecessor_id.dropna()))
        print(f'Excluding {int(linked.sum()):,} known cross-partition refinance links')
        frame = frame.loc[~linked].reset_index(drop=True)
        check_budget(ROOT, extra=150_000_000)
        pending = stage / 'calibration_2021.parquet'
        frame.to_parquet(pending, index=False, compression='zstd')
        pending.rename(path)
        (DATA / 'source_manifest.json').write_text(json.dumps({'archive': str(archive.relative_to(ROOT)), 'sha256': source_hash, 'source_type': 'annual sample', 'cutoff': '2023-01-01'}, indent=2) + '\n')
        return frame


def evaluate(labels, p):
    y = np.asarray(labels, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    return {'loans': len(y), 'events': int(y.sum()), 'actual_rate': y.mean(),
            'mean_pd': p.mean(), 'pred_over_actual': p.mean() / y.mean(),
            'brier': brier_score_loss(y, p), 'log_loss': log_loss(y, p, labels=[0, 1]),
            'roc_auc': roc_auc_score(y, p)}


def main():
    model_path = ROOT / 'models/pd/variants/B/xgboost.joblib'
    test_path = ROOT / 'reports/tables/test_predictions.parquet'
    for path in (model_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    frame = prepare()
    if frame.empty or not frame.loan_identifier.is_unique:
        raise ValueError('Invalid 2021 calibration data')
    if not (pd.to_datetime(frame.as_of_date) + pd.DateOffset(months=12) < CUTOFF).all():
        raise ValueError('2021 label horizon crosses test boundary')
    y = frame[TARGET].astype(int).to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError('Calibration requires both event and non-event labels')
    print(f'2021 eligible loans: {len(y):,}; events: {y.sum():,}; rate: {y.mean():.4%}')
    bundle = joblib.load(model_path)
    raw = _predict_xgb(bundle['model'], bundle['levels'], add_rate_spread(frame),
                       bundle['features'], bundle['numeric'], bundle['categorical'])
    clipped = np.clip(raw, 1e-8, 1 - 1e-8)
    logits = np.log(clipped / (1 - clipped))
    fit = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(logits.reshape(-1, 1), y)
    cal = PlattCalibrator(float(fit.coef_[0, 0]), float(fit.intercept_[0]))
    if int(y.sum()) < 100:
        print('WARNING: fewer than 100 events; calibration coefficients may be unstable.')
    if cal.coefficient <= 0:
        print('WARNING: non-positive 2021 Platt slope; excluding it from candidate comparison.')
    test = pd.read_parquet(test_path, columns=[TARGET, 'B_xgboost_raw', 'B_xgboost_calibrated'])
    test_raw = test['B_xgboost_raw'].to_numpy()
    old = bundle['calibrator']
    if not np.allclose(old.predict(test_raw), test['B_xgboost_calibrated'].to_numpy(), rtol=1e-5, atol=1e-8):
        raise ValueError('Saved test predictions do not match the loaded calibrator; check model/report versions')
    def adjusted(p):
        return expit(logit(np.clip(old.predict(p), 1e-8, 1-1e-8)) + shift)
    old_logits = logit(np.clip(old.predict(raw), 1e-8, 1-1e-8))
    shift = brentq(lambda delta: expit(old_logits + delta).mean() - y.mean(), -60, 60)
    rows = []
    for split, labels, methods in [
        ('2021 fitting sample', y, {'Raw XGBoost': raw, 'Existing 2018 calibration': old.predict(raw),
                                    '2021 intercept-only (in sample)': adjusted(raw),
                                    **({'2021 Platt (in sample)': cal.predict(raw)} if cal.coefficient > 0 else {})}),
        ('2023 vintage retrospective test', test[TARGET], {'Raw XGBoost': test_raw,
          'Existing 2018 calibration': test['B_xgboost_calibrated'], '2021 intercept-only': adjusted(test_raw),
          **({'2021 Platt': cal.predict(test_raw)} if cal.coefficient > 0 else {})})]:
        for method, probs in methods.items():
            rows.append({'split': split, 'method': method, **evaluate(labels, probs)})
    results = pd.DataFrame(rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORT / 'temporal_calibration_comparison.csv', index=False)
    (REPORT / 'platt_2021_parameters.json').write_text(json.dumps({'coefficient': cal.coefficient,
        'intercept': cal.intercept, 'platt_positive_slope': cal.coefficient > 0, 'intercept_only_shift': shift, 'fit_rows': len(y), 'fit_events': int(y.sum()),
        'latest_allowed_horizon': '2022-12-01', 'test_status': 'retrospective'}, indent=2) + '\n')
    print('Note: rate spreads for the 2021 sample use sample-based month/term medians.')
    print(results.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    print(f'Results: {REPORT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
