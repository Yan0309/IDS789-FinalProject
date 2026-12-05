"""Validate full 2021 calibration without re-ingestion or overwriting outputs.

Run as python -m src.pd_full_recalibration_validation from repository root.
Requires the previously completed full-data experiment and the existing sample
validation module. No training of XGBoost/LGD; no 2023 labels used for fitting.
Uncertainty: joint sandwich-normal calibration parameter draws plus paired
nonparametric test-loan bootstrap. Not a full refit bootstrap of 2021 loans.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import gc

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.credit_model import add_rate_spread, _predict_xgb
from src.pd_recalibration_validation import (
    TARGET, METHODS, clip, fit, predict, metrics, table, groups,
    calibration_diagnostic, ecl_comparison,
)
# Importing the sample validation module also provides the __main__
# PlattCalibrator alias required by the saved original model.


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def joint_covariance(y, raw, old, par, chunk=200_000):
    """Loan-level robust sandwich covariance, order shift, slope, intercept."""
    a = np.zeros((3, 3)); b = np.zeros((3, 3)); score_sum = np.zeros(3)
    for start in range(0, len(y), chunk):
        sl = slice(start, start + chunk)
        r, o, yy = raw[sl], old[sl], y[sl]
        pi = expit(o + par[0]); pp = expit(r * par[1] + par[2])
        wi = pi * (1 - pi); wp = pp * (1 - pp)
        a[0, 0] += wi.sum()
        a[1, 1] += np.dot(wp, r*r)
        a[1, 2] += np.dot(wp, r)
        a[2, 1] += np.dot(wp, r)
        a[2, 2] += wp.sum()
        s = np.column_stack((yy-pi, (yy-pp)*r, yy-pp))
        b += s.T @ s
        score_sum += s.sum(axis=0)
    b -= np.outer(score_sum, score_sum) / len(y)
    inv = np.linalg.inv(a)
    cov = inv @ b @ inv.T * len(y)/(len(y)-3)
    cov = (cov + cov.T)/2
    if not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() < -1e-12:
        raise ValueError('Invalid calibration covariance')
    return cov


def uncertainty(y, raw, old, par, cov, n, seed=789):
    """Approximate joint calibration uncertainty and paired test resampling."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        pp = rng.multivariate_normal(par, cov, check_valid='raise')
        if pp[1] <= 0:
            raise ValueError('Nonpositive slope in normal approximation; review uncertainty method')
        it = rng.integers(0, len(y), size=len(y))
        yy = y[it]
        if yy.sum() == 0:
            raise ValueError('No events in a test draw')
        probs = predict(raw[it], old[it], pp)
        mean = probs.mean(axis=0)
        err = abs(mean - yy.mean())
        br = ((probs-yy[:, None])**2).mean(axis=0)
        ll = -(yy[:, None]*np.log(probs)+(1-yy[:, None])*np.log1p(-probs)).mean(axis=0)
        for j, name in enumerate(METHODS):
            rows.append(dict(replicate=i, method=name, mean_pd=mean[j],
                pred_over_actual=mean[j]/yy.mean(), absolute_rate_error=err[j],
                brier=br[j], log_loss=ll[j], delta_abs_rate_error=err[j]-err[0],
                delta_brier=br[j]-br[0], delta_log_loss=ll[j]-ll[0]))
        if (i+1) % 50 == 0:
            print(f'Uncertainty draws: {i+1}/{n}', flush=True)
    draws = pd.DataFrame(rows)
    ci = []
    for m, g in draws.groupby('method', sort=False):
        for metric in draws.columns.difference(['method', 'replicate']):
            ci.append(dict(method=m, metric=metric, replicates=len(g),
                           lower_95=g[metric].quantile(.025), upper_95=g[metric].quantile(.975)))
    return draws, pd.DataFrame(ci)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--draws', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=200_000)
    args = ap.parse_args()
    if args.draws < 20 or args.batch_size <= 0:
        ap.error('At least 20 draws and positive batch size required')
    root = Path.cwd()
    cal_path = root/'data/recalibration_2021/calibration_2021.parquet'
    param_path = root/'reports/calibration_2021/platt_2021_parameters.json'
    model_path = root/'models/pd/variants/B/xgboost.joblib'
    test_path = root/'reports/tables/test_predictions.parquet'
    manifest_path = cal_path.parent/'source_manifest.json'
    for p in (cal_path, param_path, model_path, test_path, manifest_path):
        if not p.is_file(): raise FileNotFoundError(p)
    saved = json.loads(param_path.read_text())
    bundle = joblib.load(model_path)
    # Read only model inputs and verification metadata. Compute rate medians over
    # the complete eligible population, before batching predictions.
    columns = list(dict.fromkeys(['loan_identifier','refinance_predecessor_id',
        'as_of_date', 'original_loan_term','original_interest_rate',
        'baseline_interest_rate', TARGET] + [c for c in bundle['features']
        if c not in ('original_rate_spread','baseline_rate_spread')]))
    print('Reading compact full 2021 calibration data...', flush=True)
    cal = pd.read_parquet(cal_path, columns=columns)
    test = pd.read_parquet(test_path, columns=['loan_identifier','as_of_date',
        'source_cohort','classic_fico','original_interest_rate',TARGET,
        'B_xgboost_raw','B_xgboost_calibrated'])
    cal['as_of_date'] = pd.to_datetime(cal.as_of_date)
    test['as_of_date'] = pd.to_datetime(test.as_of_date)
    if not cal.loan_identifier.is_unique or not test.loan_identifier.is_unique:
        raise ValueError('Duplicate loan identifiers')
    if not (cal.as_of_date+pd.DateOffset(months=12)<min(pd.Timestamp('2023-01-01'), test.as_of_date.min())).all():
        raise ValueError('Calibration horizon crosses 2023 boundary')
    for frame in (cal,test):
        if frame.loan_identifier.isna().any() or not frame[TARGET].isin([0,1]).all():
            raise ValueError('Invalid identifiers or target')
    for split in ('train','validation','calibration','test'):
        other = pd.read_parquet(root/'data/modeling/pd'/f'{split}.parquet',
                                columns=['loan_identifier','refinance_predecessor_id'])
        if (cal.loan_identifier.isin(other.loan_identifier).any() or
            cal.refinance_predecessor_id.isin(other.loan_identifier).any() or
            cal.loan_identifier.isin(other.refinance_predecessor_id.dropna()).any()):
            raise ValueError(f'Loan overlap or known cross-partition refinance link: {split}')
        if split == 'test' and (len(other)!=len(test) or not test.loan_identifier.isin(other.loan_identifier).all()):
            raise ValueError('Test report loan IDs do not match original test partition')
        del other
    if cal.loan_identifier.isin(test.loan_identifier).any(): raise ValueError('Test overlap')
    yc = cal[TARGET].to_numpy(dtype=np.int8, copy=True)
    yt = test[TARGET].to_numpy(dtype=np.int8)
    if len(yc)!=saved['fit_rows'] or int(yc.sum())!=saved['fit_events']:
        raise ValueError('Saved full-data coefficients do not match calibration counts')
    print(f'Eligible loans: {len(yc):,}; events: {yc.sum():,}', flush=True)
    frame = add_rate_spread(cal)
    del cal
    gc.collect()
    parts=[]
    for start in range(0,len(frame),args.batch_size):
        parts.append(_predict_xgb(bundle['model'],bundle['levels'],
            frame.iloc[start:start+args.batch_size],bundle['features'],
            bundle['numeric'],bundle['categorical']))
        if start == 0 or (start//args.batch_size+1)%5 == 0:
            print(f'Frozen-model scores: {min(start+args.batch_size,len(frame)):,}/{len(frame):,}',flush=True)
    raw = np.concatenate(parts)
    del frame, parts
    gc.collect()
    if not np.isfinite(raw).all(): raise ValueError('Invalid raw scores')
    old = bundle['calibrator']; old_test = old.predict(test.B_xgboost_raw.to_numpy())
    if not np.allclose(old_test,test.B_xgboost_calibrated,rtol=1e-5,atol=1e-8):
        raise ValueError('Saved baseline model/predictions mismatch')
    rc = logit(clip(raw)); oc = logit(clip(old.predict(raw)))
    rt = logit(clip(test.B_xgboost_raw)); ot = logit(clip(old_test))
    # Reproduce the original full-data script's logit dtype and fitting method.
    clipped = np.clip(raw,1e-8,1-1e-8)
    logits = np.log(clipped/(1-clipped))
    lr = LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000).fit(logits.reshape(-1,1),yc)
    if not np.allclose([lr.coef_[0,0],lr.intercept_[0]],
                       [saved['coefficient'],saved['intercept']],rtol=5e-5,atol=1e-6):
        raise ValueError('Recomputed Platt coefficients differ from saved full-data fit; review model/data identity')
    del raw, clipped, logits, lr, bundle
    gc.collect()
    shift = brentq(lambda d: expit(oc+d).mean()-yc.mean(),-60,60)
    par = np.array([shift,saved['coefficient'],saved['intercept']],dtype=float)
    if par[1]<=0: raise ValueError('Nonpositive Platt slope')
    out = root/'reports'/('pd_full_recalibration_validation_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    pred = predict(rt,ot,par)
    overall = table(yt,pred)
    overall.to_csv(out/'test_metrics.csv',index=False)
    print('\n2023 RETROSPECTIVE TEST (2021 = FULL DATA)\n',overall.to_string(index=False),flush=True)
    (out/'full_2021_parameters.json').write_text(json.dumps({**saved,
        'intercept_only_shift':float(shift),'scope':'full 2021 eligible population'},indent=2)+'\n')
    # Compare sample coefficients on identical frozen 2023 raw scores, if available.
    sample_path = root/'reports/calibration_2021_sample/platt_2021_parameters.json'
    if sample_path.is_file():
        s = json.loads(sample_path.read_text())
        sample_pred = predict(rt,ot,[s['intercept_only_shift'],s['coefficient'],s['intercept']])
        names = ['2018 Platt','2021 sample intercept-only','2021 sample Platt']
        compare = pd.DataFrame([dict(method=m,**metrics(yt,sample_pred[:,i])) for i,m in enumerate(names)])
        full = overall.iloc[1:].copy(); full['method']=['2021 full intercept-only','2021 full Platt']
        pd.concat([compare,full],ignore_index=True).to_csv(out/'sample_vs_full_test.csv',index=False)
        del sample_pred
    # Fixed raw scores; stratified folds validate calibration, not the whole feature pipeline.
    oof = np.empty((len(yc),3)); fold_rows=[]
    for k,(tr,va) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=789).split(rc,yc),1):
        fp = fit(yc[tr],rc[tr],oc[tr])
        if fp[1]<=0: raise ValueError(f'Nonpositive Platt slope in fold {k}')
        oof[va] = predict(rc[va],oc[va],fp)
        fold_rows.append(table(yc[va],oof[va]).assign(fold=k,platt_slope=fp[1]))
        print(f'Cross-validation fold {k}/5 completed',flush=True)
    cv = table(yc,oof); cv.to_csv(out/'2021_cross_validation.csv',index=False)
    pd.concat(fold_rows).to_csv(out/'2021_cross_validation_folds.csv',index=False)
    print('\n2021 FULL-DATA CROSS-VALIDATION\n',cv.to_string(index=False),flush=True)
    del oof
    diag = pd.DataFrame([dict(method=m,**calibration_diagnostic(yt,pred[:,i])) for i,m in enumerate(METHODS)])
    diag.to_csv(out/'test_calibration_slope_intercept.csv',index=False)
    fico = pd.cut(pd.to_numeric(test.classic_fico,errors='coerce'),[-np.inf,650,700,750,800,np.inf],right=False,labels=['Below 650','650-699','700-749','750-799','800+']).astype('object')
    rate = pd.cut(pd.to_numeric(test.original_interest_rate,errors='coerce'),[-np.inf,4,5,6,7,np.inf],right=False,labels=['Below 4%','4-4.99%','5-5.99%','6-6.99%','7%+']).astype('object')
    decile = (pd.qcut(test.B_xgboost_raw,10,labels=False,duplicates='drop')+1).astype('object')
    summaries=[]
    for name,label in [('fico',fico),('interest_rate',rate),('origination_quarter',test.source_cohort.astype('object')),('risk_decile',decile)]:
        grouped=groups(test,label,pred); grouped.to_csv(out/f'test_by_{name}.csv',index=False)
        for m,g in grouped.groupby('method',sort=False):
            summaries.append(dict(grouping=name,method=m,weighted_abs_error_bps=1e4*np.average(g.absolute_rate_error,weights=g.loans)))
        if name=='risk_decile':
            fig,ax=plt.subplots(figsize=(6.5,5.5)); mx=max(grouped.mean_pd.max(),grouped.actual_rate.max())*1.1
            ax.plot([0,mx],[0,mx],'--',label='Perfect calibration')
            for m,g in grouped.groupby('method',sort=False):
                g=g.assign(order=g.group.astype(int)).sort_values('order'); ax.plot(g.mean_pd,g.actual_rate,'o-',label=m)
            ax.set(xlabel='Mean predicted PD',ylabel='Observed event rate',title='2023 vintage: full-2021 calibration'); ax.legend(); fig.tight_layout(); fig.savefig(out/'reliability_curve.png',dpi=160); plt.close(fig)
    pd.DataFrame(summaries).to_csv(out/'weighted_segment_error.csv',index=False)
    try:
        ecl=ecl_comparison(root,test,pred,out)
        print('\nECL SCENARIOS\n',ecl[['method','scenario','expected_loss','ecl_rate','loss_change_vs_original_pct']].to_string(index=False),flush=True)
    except (FileNotFoundError,KeyError,ValueError) as ex:
        (out/'ecl_not_completed.txt').write_text(str(ex)+'\n')
        print('ECL not completed:',ex,flush=True)
    print('\nEstimating calibration parameter covariance and paired test uncertainty...',flush=True)
    cov=joint_covariance(yc,rc,oc,par)
    names=['intercept_only_shift','platt_coefficient','platt_intercept']
    pd.DataFrame(cov,index=names,columns=names).to_csv(out/'parameter_covariance.csv')
    pd.DataFrame({'parameter':names,'estimate':par,'standard_error':np.sqrt(np.diag(cov))}).to_csv(out/'parameter_standard_errors.csv',index=False)
    draws,ci=uncertainty(yt,rt,ot,par,cov,args.draws)
    draws.to_csv(out/'uncertainty_draws.csv',index=False); ci.to_csv(out/'uncertainty_95ci.csv',index=False)
    (out/'validation_notes.json').write_text(json.dumps(dict(
        fit_rows=len(yc),fit_events=int(yc.sum()),test_rows=len(yt),test_events=int(yt.sum()),
        data_scope='full 2021 eligible population; 2021 method labels refer to full data',
        test_status='retrospective, previously inspected; no new independent evaluation',
        cross_validation='stratified loan-level folds; frozen scores and full eligible-population month/term medians fixed',
        uncertainty='joint robust sandwich-normal draws for fitted calibration parameters plus paired nonparametric test-loan bootstrap; not a full refit bootstrap',
        uncertainty_draws=args.draws,uncertainty_limitations='independent loans; conditional on frozen model and computed rate medians; no macro/vintage uncertainty',
        ecl_scope='same saved acquisition-month portfolio; fixed LGD, EAD and scenario assumptions; not realized loss validation',
        source_sha256={str(p.relative_to(root)):sha256(p) for p in (cal_path,param_path,manifest_path,model_path,test_path)}),indent=2)+'\n')
    print('\nFULL VALIDATION OUTPUT:',out.relative_to(root),flush=True)


if __name__=='__main__': main()
