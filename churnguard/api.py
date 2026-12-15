import os, math, json, sqlite3, hashlib
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from churnguard.data import ROOT
from churnguard.train import probability
app=FastAPI(title='ChurnGuard AI',version='2.0.0')
DATASET=os.environ.get('CHURNGUARD_DATASET','demo')
if DATASET not in {'demo','telco','iranian'}: raise RuntimeError('Invalid dataset setting')
ART=ROOT/'artifacts'/DATASET
DB=Path(os.environ.get('CHURNGUARD_DB',str(ROOT/'artifacts'/'audit.sqlite3')))
@lru_cache
def bundle():
    if not (ART/'model.joblib').exists(): raise HTTPException(503,'Train the selected dataset first')
    # Only load locally generated, trusted joblib files.
    b=joblib.load(ART/'model.joblib')
    if b['dataset']!=DATASET: raise HTTPException(503,'Artifact dataset mismatch')
    return b
class Batch(BaseModel):
    model_config=ConfigDict(extra='forbid')
    customers:list[dict]=Field(min_length=1,max_length=2000)
class Scenario(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    customers:list[dict]=Field(min_length=1,max_length=2000)
    monthly_margin:float=Field(ge=0,le=100000)
    months:int=Field(ge=1,le=36)
    effectiveness:float=Field(ge=0,le=1)
    contact_cost:float=Field(ge=0,le=100000)
    capacity:int=Field(ge=0,le=2000)
def validate(rows,b):
    schema=b['schema']; clean=[]
    for i,row in enumerate(rows):
        if set(row)!=set(schema): raise HTTPException(422,f'Row {i+1}: expected exactly the schema fields; missing={sorted(set(schema)-set(row))}, extra={sorted(set(row)-set(schema))}')
        v={}
        for k,s in schema.items():
            x=row[k]
            if x is None: v[k]=np.nan; continue
            if s['kind']=='number':
                if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<0: raise HTTPException(422,f'Row {i+1}: invalid numeric {k}')
                v[k]=float(x)
            else:
                if not isinstance(x,str) or x not in s['options']: raise HTTPException(422,f'Row {i+1}: unknown category {k}')
                v[k]=x
        if all(pd.isna(x) for x in v.values()): raise HTTPException(422,'All features missing')
        clean.append(v)
    return pd.DataFrame(clean,columns=list(schema))
def audit(n,p):
    # Local aggregate log only: never persist customer input records.
    with sqlite3.connect(DB) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS audit (ts TEXT, dataset TEXT, n INTEGER, mean_probability REAL)'); conn.execute('INSERT INTO audit VALUES (?,?,?,?)',(datetime.now(timezone.utc).isoformat(),DATASET,n,float(np.mean(p))))
def scored(p,b):
    return [{'probability':float(x),'risk_band':'high' if x>=.6 else 'medium' if x>=.3 else 'low','flagged':bool(x>=b['threshold'])} for x in p]
@app.get('/')
def home(): return FileResponse(ROOT/'static'/'index.html')
@app.get('/health')
def health(): return {'status':'ok','dataset':DATASET,'trained':(ART/'model.joblib').exists()}
@app.get('/schema')
def schema():
    b=bundle(); return {'dataset':DATASET,'model':b['model_name'],'threshold':b['threshold'],'features':b['schema'],'version':b['version']}
@app.get('/report')
def report():
    bundle(); return json.loads((ART/'report.json').read_text())
@app.post('/predict')
def predict(request:Batch):
    b=bundle(); X=validate(request.customers,b); p=probability(b,X); audit(len(X),p); result=scored(p,b)
    if len(X)==1:
        variants=pd.concat([X.copy() for _ in X.columns],ignore_index=True)
        for j,c in enumerate(X.columns): variants.loc[j,c]=b['reference'][c]
        pp=probability(b,variants); result[0]['explanation']=sorted([{'feature':c,'reference':b['reference'][c],'probability_delta':float(p[0]-pp[j])} for j,c in enumerate(X.columns)],key=lambda z:abs(z['probability_delta']),reverse=True)
    return {'dataset':DATASET,'synthetic':DATASET=='demo','threshold':b['threshold'],'predictions':result}
@app.post('/scenario')
def scenario(request:Scenario):
    b=bundle(); X=validate(request.customers,b); p=probability(b,X); benefit=p*request.effectiveness*request.monthly_margin*request.months-request.contact_cost; order=np.argsort(-benefit,kind='stable'); chosen=order[benefit[order]>0][:request.capacity]; saved=float(np.sum(p[chosen])*request.effectiveness); gross=saved*request.monthly_margin*request.months; cost=len(chosen)*request.contact_cost
    return {'targeted':len(chosen),'expected_prevented_churn':saved,'gross_margin_saved':gross,'campaign_cost':cost,'net_expected_margin':gross-cost,'selected_rows':chosen.tolist(),'assumption':'Hypothetical uniform intervention effectiveness, not causal uplift.'}
@app.post('/drift')
def drift(request:Batch):
    b=bundle(); X=validate(request.customers,b); out=[]
    for c,s in b['baseline'].items():
        a=X[c]; base=np.array(s['counts'],float)
        if s['kind']=='numeric': counts=np.bincount(np.searchsorted(s['edges'],a.dropna(),side='right'),minlength=len(s['edges'])+1).tolist()+[int(a.isna().sum())]
        else: counts=[int((a==v).sum()) for v in s['labels']]+[int(a.isna().sum()),int((a.notna()&~a.isin(s['labels'])).sum())]
        tv=float(.5*np.abs(base/base.sum()-np.array(counts)/len(X)).sum()); out.append({'feature':c,'total_variation':tv,'flag':tv>=.2 and len(X)>=100})
    return {'n':len(X),'minimum_recommended_n':100,'features':sorted(out,key=lambda r:r['total_variation'],reverse=True),'note':'Heuristic distribution shift; not evidence of performance degradation.'}
