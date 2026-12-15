import argparse, hashlib, json, platform
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,confusion_matrix,roc_curve,precision_recall_curve
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from churnguard.data import ROOT,load,demo
SEED=42
def metrics(y,p,t):
    pred=p>=t
    return dict(roc_auc=float(roc_auc_score(y,p)),pr_auc_ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),mcc=float(matthews_corrcoef(y,pred)),confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())
def raw_probability(model,X): return np.clip(model.predict_proba(X)[:,1],1e-6,1-1e-6)
def logit(p): return np.log(p/(1-p)).reshape(-1,1)
def probability(bundle,X): return bundle['calibrator'].predict_proba(logit(raw_probability(bundle['model'],X)))[:,1]
def policy_threshold(y,p,fp=1.,fn=5.):
    ts=np.r_[0,np.unique(p),1]; y=np.asarray(y); costs=[fp*np.sum((p>=t)&(y==0))+fn*np.sum((p<t)&(y==1)) for t in ts]
    return float(ts[np.flatnonzero(np.asarray(costs)==min(costs))[-1]])
def distribution(X,num,cat):
    out={}
    for c in num:
        a=X[c].dropna(); edges=np.unique(a.quantile([.2,.4,.6,.8]).to_numpy()); counts=np.bincount(np.searchsorted(edges,a,side='right'),minlength=len(edges)+1).tolist()+[int(X[c].isna().sum())]; out[c]={'kind':'numeric','edges':edges.tolist(),'counts':counts}
    for c in cat:
        labels=sorted(X[c].dropna().unique().tolist()); out[c]={'kind':'categorical','labels':labels,'counts':[int((X[c]==v).sum()) for v in labels]+[int(X[c].isna().sum()),0]}
    return out
def train(dataset,path,out,fp=1.,fn=5.,quick=False):
    X,y,audit,g,num,cat=load(dataset,path); out.mkdir(parents=True,exist_ok=True)
    folds=[v for _,v in StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(X,y,g)]; fit=np.concatenate(folds[:3]); test=folds[4]; hold=folds[3]
    ca,po=next(StratifiedGroupKFold(2,shuffle=True,random_state=SEED+1).split(X.iloc[hold],y.iloc[hold],g[hold])); cal=hold[ca]; pol=hold[po]; parts=[fit,cal,pol,test]
    assert len(set.union(*(set(g[i]) for i in parts)))==sum(len(set(g[i])) for i in parts)
    if any(y.iloc[i].nunique()!=2 for i in parts): raise ValueError('Each split must contain both classes')
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])
    specs={'Dummy':(DummyClassifier(strategy='prior'),{}),'Logistic regression':(LogisticRegression(max_iter=1500,random_state=SEED),{'C':[.1,1,10],'class_weight':[None,'balanced']}),'Decision tree':(DecisionTreeClassifier(random_state=SEED),{'max_depth':[3,6,10],'class_weight':[None,'balanced']}),'Random forest':(RandomForestClassifier(n_estimators=80,random_state=SEED,n_jobs=1),{'max_depth':[5,None],'min_samples_leaf':[3,10],'class_weight':[None,'balanced']}),'Extra trees':(ExtraTreesClassifier(n_estimators=80,random_state=SEED,n_jobs=1),{'max_depth':[6,None],'min_samples_leaf':[3,10]}),'Histogram gradient boosting':(HistGradientBoostingClassifier(random_state=SEED),{'max_leaf_nodes':[7,15,31],'learning_rate':[.05,.1]})}
    cv=StratifiedGroupKFold(3 if quick else 5,shuffle=True,random_state=SEED); results=[]; models={}
    for name,(est,grid) in specs.items():
        if quick: grid={k:v[:1] for k,v in grid.items()}
        search=GridSearchCV(Pipeline([('pre',pre),('model',est)]),{'model__'+k:v for k,v in grid.items()},scoring={'ap':'average_precision','roc':'roc_auc'},refit='ap',cv=cv,n_jobs=1,error_score='raise'); search.fit(X.iloc[fit],y.iloc[fit],groups=g[fit]); j=search.best_index_; models[name]=search.best_estimator_
        results.append({'model':name,'cv_ap':float(search.best_score_),'cv_ap_sd':float(search.cv_results_['std_test_ap'][j]),'cv_roc_auc':float(search.cv_results_['mean_test_roc'][j]),'params':search.best_params_}); print(name,round(search.best_score_,4),flush=True)
    results.sort(key=lambda r:r['cv_ap'],reverse=True); winner=results[0]['model']; model=models[winner]; calibrator=LogisticRegression(C=1e6,max_iter=1000).fit(logit(raw_probability(model,X.iloc[cal])),y.iloc[cal]); refs={c:float(X.iloc[fit][c].median()) for c in num}; refs.update({c:str(X.iloc[fit][c].mode().iloc[0]) for c in cat})
    bundle={'model':model,'calibrator':calibrator,'num':num,'cat':cat,'reference':refs,'baseline':distribution(X.iloc[fit],num,cat),'dataset':dataset,'model_name':winner,'version':'2.0.0','schema':{c:{'kind':'number','default':refs[c]} for c in num}}
    bundle['schema'].update({c:{'kind':'category','default':refs[c],'options':sorted(X.iloc[fit][c].dropna().unique().tolist())} for c in cat})
    t=policy_threshold(y.iloc[pol],probability(bundle,X.iloc[pol]),fp,fn); bundle['threshold']=t; Xtest=X.iloc[test]; yt=y.iloc[test]; pt=probability(bundle,Xtest); raw=raw_probability(model,Xtest)
    rng=np.random.default_rng(SEED); boots=[]; gi=[np.flatnonzero(g[test]==v) for v in np.unique(g[test])]
    for _ in range(300):
        ix=np.concatenate([gi[j] for j in rng.integers(0,len(gi),len(gi))]); yy=yt.iloc[ix]
        if yy.nunique()==2: boots.append([roc_auc_score(yy,pt[ix]),average_precision_score(yy,pt[ix]),brier_score_loss(yy,pt[ix])])
    ci={k:np.percentile(np.asarray(boots)[:,i],[2.5,97.5]).tolist() for i,k in enumerate(['roc_auc','pr_auc_ap','brier'])}; sub=[]
    for c in audit:
        if audit[c].nunique()>10: continue
        for v in audit[c].dropna().unique():
            mask=(audit.iloc[test][c]==v).to_numpy(); yy=yt.iloc[np.flatnonzero(mask)]
            if len(yy)<30 or yy.nunique()!=2: continue
            m=metrics(yy,pt[mask],t); tn,fp_,fn_,tp=np.array(m['confusion']).ravel(); sub.append({'attribute':c,'group':str(v),'n':len(yy),'prevalence':float(yy.mean()),'recall':m['recall'],'fpr':float(fp_/(fp_+tn)),'ap':m['pr_auc_ap']})
    imp=permutation_importance(model,Xtest,yt,n_repeats=5,random_state=SEED,scoring='average_precision'); importance=sorted([{'feature':c,'mean_ap_drop':float(v),'sd':float(s)} for c,v,s in zip(X.columns,imp.importances_mean,imp.importances_std)],key=lambda r:r['mean_ap_drop'],reverse=True); fpr,tpr,_=roc_curve(yt,pt); prec,rec,_=precision_recall_curve(yt,pt); obs,pred=calibration_curve(yt,pt,n_bins=10,strategy='quantile')
    report={'dataset':dataset,'synthetic':dataset=='demo','quick':quick,'data_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'seed':SEED,'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'rows':len(X),'churn_rate':float(y.mean()),'missing':X.isna().sum().to_dict(),'split_sizes':dict(zip(['fit','calibration','policy','test'],map(len,parts))),'winner':winner,'cv':results,'threshold':t,'costs':{'fp':fp,'fn':fn},'test_calibrated':metrics(yt,pt,t),'test_at_0_5':metrics(yt,pt,.5),'test_raw_at_0_5':metrics(yt,raw,.5),'bootstrap_ci95':ci,'subgroups':sub,'permutation_importance':importance,'curves':{'roc':{'x':fpr.tolist(),'y':tpr.tolist()},'pr':{'x':rec.tolist(),'y':prec.tolist()},'calibration':{'x':pred.tolist(),'y':obs.tolist()}},'eda':{'categorical_churn':{c:[{'value':str(v),'n':len(ix),'rate':float(y.iloc[ix].mean())} for v,ix in X.groupby(c,dropna=False).indices.items()] for c in cat},'numeric_summary':X[num].describe().fillna(0).to_dict()}}
    joblib.dump(bundle,out/'model.joblib',compress=3); (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)); pd.DataFrame({'row':np.arange(len(X)),'split':np.select([np.isin(np.arange(len(X)),i) for i in parts],['fit','calibration','policy','test'],default='ERROR')}).to_csv(out/'splits.csv',index=False); pd.DataFrame({'row':test,'actual':yt.to_numpy(),'probability':pt,'prediction':(pt>=t).astype(int)}).to_csv(out/'test_predictions.csv',index=False); print('Winner:',winner,'test:',report['test_calibrated'],flush=True); return report
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['demo','telco','iranian'],default='demo'); p.add_argument('--input',type=Path); p.add_argument('--output',type=Path); p.add_argument('--quick',action='store_true'); p.add_argument('--fp-cost',type=float,default=1); p.add_argument('--fn-cost',type=float,default=5); a=p.parse_args()
    if not np.isfinite([a.fp_cost,a.fn_cost]).all() or min(a.fp_cost,a.fn_cost)<=0: p.error('Costs must be finite and positive')
    path=a.input or ROOT/'data'/f'{a.dataset}.csv'
    if a.dataset=='demo' and not path.exists(): demo()
    train(a.dataset,path,a.output or ROOT/'artifacts'/a.dataset,a.fp_cost,a.fn_cost,a.quick)
