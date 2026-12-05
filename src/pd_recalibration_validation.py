"""Read-only validation of 2021 sample recalibration. Run from repository root.
Outputs a new timestamped reports/pd_recalibration_validation_* directory.
Does not refit XGBoost or replace any data, model or report. All test results
are retrospective. Bootstrap assumes independent loans and conditions on raw
scores (including sample-based rate medians) and the original frozen model.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import __main__
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.credit_model import (PlattCalibrator, add_rate_spread, _predict_xgb,
                              load_config, estimate_p_liq)
__main__.PlattCalibrator = PlattCalibrator

TARGET = 'serious_delinquency_12m'
METHODS = ['2018 Platt', '2021 intercept-only', '2021 Platt']
EPS = 1e-8

def clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)

def fit(y, raw_logit, old_logit):
    shift = brentq(lambda d: expit(old_logit + d).mean()-y.mean(), -60, 60)
    lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
    lr.fit(raw_logit.reshape(-1,1), y)
    return np.array([shift, lr.coef_[0,0], lr.intercept_[0]])

def predict(raw_logit, old_logit, params):
    shift, slope, intercept = params
    return np.column_stack([clip(expit(old_logit)), clip(expit(old_logit+shift)),
                            clip(expit(slope*raw_logit+intercept))])

def metrics(y,p):
    p=clip(p); y=np.asarray(y,dtype=int)
    observed=y.mean(); predicted=p.mean()
    return dict(loans=len(y), events=int(y.sum()), actual_rate=observed,
                mean_pd=predicted, expected_defaults=p.sum(),
                pred_over_actual=predicted/observed if observed else np.nan,
                absolute_rate_error=abs(predicted-observed),
                brier=np.mean((y-p)**2),
                log_loss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)),
                roc_auc=roc_auc_score(y,p) if 0<y.sum()<len(y) else np.nan)

def table(y, pred):
    return pd.DataFrame([{'method':m, **metrics(y,pred[:,i])} for i,m in enumerate(METHODS)])

def groups(frame, label, pred):
    rows=[]; y=frame[TARGET].to_numpy(dtype=int)
    labels=pd.Series(label).reset_index(drop=True).astype('object').fillna('Missing')
    for name, idx in labels.groupby(labels,sort=False).groups.items():
        ix=np.asarray(idx,dtype=int)
        for i,m in enumerate(METHODS):
            rows.append({'group':str(name),'method':m, **metrics(y[ix],pred[ix,i])})
    return pd.DataFrame(rows)

def calibration_diagnostic(y,p):
    x=logit(clip(p)); d=brentq(lambda a: expit(x+a).mean()-y.mean(),-60,60)
    lr=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000).fit(x.reshape(-1,1),y)
    return {'calibration_in_large_logodds':d,'joint_intercept':float(lr.intercept_[0]),
            'calibration_slope':float(lr.coef_[0,0])}

def bootstrap(ycal, rcal, ocal, ytest, rt, ot, n, seed):
    rng=np.random.default_rng(seed); rows=[]
    # Independent resampling of calibration and test loans; same test draws for all methods.
    for b in range(n):
        ic=rng.integers(0,len(ycal),len(ycal)); it=rng.integers(0,len(ytest),len(ytest))
        if len(np.unique(ycal[ic]))!=2 or len(np.unique(ytest[it]))!=2: continue
        par=fit(ycal[ic],rcal[ic],ocal[ic]); yy=ytest[it]; pp=predict(rt[it],ot[it],par)
        err=np.abs(pp.mean(axis=0)-yy.mean()); br=np.mean((pp-yy[:,None])**2,axis=0)
        ll=-np.mean(yy[:,None]*np.log(pp)+(1-yy[:,None])*np.log1p(-pp),axis=0)
        for j,m in enumerate(METHODS):
            rows.append(dict(replicate=b,method=m,mean_pd=pp[:,j].mean(),
                pred_over_actual=pp[:,j].mean()/yy.mean(), absolute_rate_error=err[j],
                brier=br[j],log_loss=ll[j],delta_abs_rate_error=err[j]-err[0],
                delta_brier=br[j]-br[0],delta_log_loss=ll[j]-ll[0],platt_slope=par[1]))
    draws=pd.DataFrame(rows)
    if draws.empty: raise ValueError('No valid bootstrap draws')
    ci=[]
    for m,g in draws.groupby('method',sort=False):
        for metric in draws.columns.difference(['method','replicate']):
            ci.append(dict(method=m,metric=metric,replicates=len(g),
                           lower_95=g[metric].quantile(.025),upper_95=g[metric].quantile(.975)))
    return draws,pd.DataFrame(ci)

def ecl_comparison(root, test, pred, out):
    # Reuse saved production portfolio and frozen severity; do not fit LGD.
    config=load_config(root)['ecl']
    if config['pd_model']!='xgboost': raise ValueError('Configured ECL PD model is not XGBoost')
    port=pd.read_parquet(root/'reports/tables/ecl_portfolio.parquet')
    port['as_of_date']=pd.to_datetime(port.as_of_date)
    date=pd.Timestamp(config['portfolio_period'])
    if port.empty or not port.as_of_date.eq(date).all(): raise ValueError('Portfolio date mismatch')
    test_date=test.loc[test.as_of_date.eq(date),'loan_identifier']
    if set(port.loan_identifier)!=set(test_date): raise ValueError('Portfolio loan IDs mismatch')
    preds=pd.DataFrame(pred,columns=METHODS); preds['loan_identifier']=test.loan_identifier.to_numpy()
    port=port.merge(preds,on='loan_identifier',validate='one_to_one')
    if not np.allclose(port['pd'],port[METHODS[0]],rtol=1e-5,atol=1e-8):
        raise ValueError('Original portfolio PD differs from 2018 Variant B PD')
    if not np.allclose(port.ecl,port.pd*port.lgd*port.baseline_upb,rtol=1e-5,atol=1e-6):
        raise ValueError('Original portfolio ECL arithmetic mismatch')
    p_liq=estimate_p_liq(root)
    sev=port.lgd_severity.to_numpy(dtype=float); ead=port.baseline_upb.to_numpy(dtype=float)
    if not np.isfinite(sev).all() or not np.isfinite(ead).all() or (ead<=0).any(): raise ValueError('Invalid severity or EAD')
    rows=[]
    for m in METHODS:
        for name,s in config['scenarios'].items():
            p=np.clip(port[m].to_numpy()*float(s['pd_multiplier']),0,1)
            severity=np.clip(sev+(1-sev)*float(s['recovery_haircut']),0,1)
            liq=float(p_liq[s.get('p_liq_source','development')]['p_liq'])
            lgd=np.clip(liq*severity,0,1); loss=np.sum(p*lgd*ead)
            rows.append(dict(method=m,scenario=name,portfolio_date=str(date.date()),loans=len(port),
                             observed_events=int(port[TARGET].sum()),expected_defaults=p.sum(),
                             mean_pd=p.mean(),upb=ead.sum(),expected_loss=loss,ecl_rate=loss/ead.sum(),p_liq=liq))
    result=pd.DataFrame(rows)
    base=result[result.method.eq(METHODS[0])].set_index('scenario').expected_loss
    result['loss_change_vs_original_pct']=100*(result.expected_loss/result.scenario.map(base)-1)
    for m,g in result.groupby('method'):
        if not g.set_index('scenario').loc[['baseline','adverse','severe'],'expected_loss'].is_monotonic_increasing:
            raise ValueError(f'Nonmonotonic stress ECL: {m}')
    result.to_csv(out/'ecl_scenario_comparison.csv',index=False)
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--bootstrap',type=int,default=200); args=ap.parse_args()
    if args.bootstrap<20: raise ValueError('Use at least 20 bootstrap draws')
    root=Path.cwd(); out=root/'reports'/('pd_recalibration_validation_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    cal=pd.read_parquet(root/'data/recalibration_2021_sample/calibration_2021.parquet')
    test=pd.read_parquet(root/'reports/tables/test_predictions.parquet',columns=['loan_identifier','as_of_date','source_cohort','classic_fico','original_interest_rate',TARGET,'B_xgboost_raw','B_xgboost_calibrated'])
    cal['as_of_date']=pd.to_datetime(cal.as_of_date); test['as_of_date']=pd.to_datetime(test.as_of_date)
    if not cal.loan_identifier.is_unique or not test.loan_identifier.is_unique or cal.loan_identifier.isin(test.loan_identifier).any(): raise ValueError('Invalid or overlapping loan IDs')
    if not (cal.as_of_date+pd.DateOffset(months=12)<test.as_of_date.min()).all(): raise ValueError('Calibration horizon crosses test start')
    for frame in (cal,test):
        if not frame[TARGET].isin([0,1]).all(): raise ValueError('Nonbinary or missing target')
    bundle=joblib.load(root/'models/pd/variants/B/xgboost.joblib')
    raw=_predict_xgb(bundle['model'],bundle['levels'],add_rate_spread(cal),bundle['features'],bundle['numeric'],bundle['categorical'])
    old=bundle['calibrator']; old_test=old.predict(test.B_xgboost_raw.to_numpy())
    if not np.allclose(old_test,test.B_xgboost_calibrated,rtol=1e-5,atol=1e-8): raise ValueError('Saved model/predictions mismatch')
    yc=cal[TARGET].to_numpy(dtype=int); yt=test[TARGET].to_numpy(dtype=int)
    rc=logit(clip(raw)); oc=logit(clip(old.predict(raw))); rt=logit(clip(test.B_xgboost_raw)); ot=logit(clip(old_test))
    original=json.loads((root/'reports/calibration_2021_sample/platt_2021_parameters.json').read_text())
    par=np.array([original['intercept_only_shift'],original['coefficient'],original['intercept']])
    if original['fit_rows']!=len(yc) or original['fit_events']!=yc.sum() or not np.allclose(fit(yc,rc,oc),par,rtol=1e-5,atol=1e-7): raise ValueError('Existing 2021 parameter file does not match calibration sample/model')
    if par[1]<=0: raise ValueError('Non-positive final Platt slope')
    pred=predict(rt,ot,par); out.mkdir(parents=True,exist_ok=False)
    overall=table(yt,pred); overall.to_csv(out/'test_metrics.csv',index=False)
    print('\n2023 RETROSPECTIVE TEST\n',overall.to_string(index=False),flush=True)
    # Internal cross-validation, not a new out-of-time cohort. Score construction is fixed.
    oof=np.empty((len(yc),3)); fold_rows=[]
    for k,(tr,va) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=789).split(rc,yc),1):
        fp=fit(yc[tr],rc[tr],oc[tr]); oof[va]=predict(rc[va],oc[va],fp)
        fold_rows.append(table(yc[va],oof[va]).assign(fold=k,platt_slope=fp[1]))
    table(yc,oof).to_csv(out/'2021_cross_validation.csv',index=False)
    pd.concat(fold_rows).to_csv(out/'2021_cross_validation_folds.csv',index=False)
    diag=pd.DataFrame([dict(method=m,**calibration_diagnostic(yt,pred[:,i])) for i,m in enumerate(METHODS)])
    diag.to_csv(out/'test_calibration_slope_intercept.csv',index=False)
    fico=pd.cut(pd.to_numeric(test.classic_fico,errors='coerce'),[-np.inf,650,700,750,800,np.inf],right=False,labels=['Below 650','650-699','700-749','750-799','800+']).astype('object')
    rate=pd.cut(pd.to_numeric(test.original_interest_rate,errors='coerce'),[-np.inf,4,5,6,7,np.inf],right=False,labels=['Below 4%','4-4.99%','5-5.99%','6-6.99%','7%+']).astype('object')
    decile=(pd.qcut(test.B_xgboost_raw,10,labels=False,duplicates='drop')+1).astype('object')
    for name,label in [('fico',fico),('interest_rate',rate),('origination_quarter',test.source_cohort.astype('object')),('risk_decile',decile)]:
        grouped=groups(test,label,pred); grouped.to_csv(out/f'test_by_{name}.csv',index=False)
        if name=='risk_decile':
            fig,ax=plt.subplots(figsize=(6.5,5.5)); mx=max(grouped.mean_pd.max(),grouped.actual_rate.max())*1.1
            ax.plot([0,mx],[0,mx],'--',label='Perfect calibration')
            for m,g in grouped.groupby('method',sort=False):
                g=g.assign(order=g.group.astype(int)).sort_values('order'); ax.plot(g.mean_pd,g.actual_rate,'o-',label=m)
            ax.set(xlabel='Mean predicted PD',ylabel='Observed event rate',title='2023 vintage: common raw-score risk deciles'); ax.legend(); fig.tight_layout(); fig.savefig(out/'reliability_curve.png',dpi=160); plt.close(fig)
    print('\n2021 CROSS-VALIDATION\n',table(yc,oof).to_string(index=False),flush=True)
    try:
        ecl=ecl_comparison(root,test,pred,out); print('\nECL SCENARIOS\n',ecl[['method','scenario','expected_loss','ecl_rate','loss_change_vs_original_pct']].to_string(index=False),flush=True)
    except (FileNotFoundError,KeyError,ValueError) as ex:
        (out/'ecl_not_completed.txt').write_text(str(ex)+'\n'); print('ECL not completed:',ex,flush=True)
    print('\nBootstrapping calibration and test loans...',flush=True)
    draws,ci=bootstrap(yc,rc,oc,yt,rt,ot,args.bootstrap,789)
    draws.to_csv(out/'bootstrap_draws.csv',index=False); ci.to_csv(out/'bootstrap_95ci.csv',index=False)
    (out/'validation_notes.json').write_text(json.dumps({'fit_rows':len(yc),'fit_events':int(yc.sum()),'test_rows':len(yt),'test_events':int(yt.sum()),'bootstrap_requested':args.bootstrap,'bootstrap_completed':int(draws.replicate.nunique()),'test_status':'retrospective, previously inspected; no new independent evaluation','cross_validation':'stratified loan-level folds within 2021; raw scores fixed, not temporal holdout','bootstrap_limitations':'independent loans; conditional on frozen model and computed sample medians; no macro/vintage uncertainty','ecl_scope':'same saved acquisition-month portfolio; hold LGD, EAD and stress assumptions fixed; not realized loss validation'},indent=2)+'\n')
    print('\nVALIDATION OUTPUT:',out.relative_to(root),flush=True)

if __name__=='__main__': main()
