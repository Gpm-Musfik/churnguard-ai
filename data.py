from pathlib import Path
import argparse, hashlib, io, urllib.request, zipfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
URLS={'telco':'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv','iranian':'https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip'}
TEL_NUM=['tenure','MonthlyCharges','TotalCharges']
TEL_CAT=['Partner','Dependents','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod']
IR_NUM=['Call Failure','Complains','Subscription Length','Charge Amount','Seconds of Use','Frequency of use','Frequency of SMS','Distinct Called Numbers','Tariff Plan']
def download(dataset):
    with urllib.request.urlopen(URLS[dataset],timeout=60) as r: raw=r.read(10_000_001)
    if len(raw)>10_000_000: raise ValueError('Download too large')
    if dataset=='iranian':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names=[n for n in z.namelist() if n.lower().endswith('.csv')]
            if len(names)!=1: raise ValueError('Expected one CSV')
            raw=z.read(names[0])
    dest=ROOT/'data'/f'{dataset}.csv'; dest.write_bytes(raw); print(dest,hashlib.sha256(raw).hexdigest())
def demo(n=2500,seed=42):
    r=np.random.default_rng(seed); df=pd.DataFrame({'customerID':[f'DEMO-{i:05d}' for i in range(n)],'gender':r.choice(['Female','Male'],n),'SeniorCitizen':r.binomial(1,.16,n),'tenure':r.integers(0,73,n),'Contract':r.choice(['Month-to-month','One year','Two year'],n,p=[.55,.25,.20]),'InternetService':r.choice(['DSL','Fiber optic','No'],n,p=[.35,.45,.20]),'PhoneService':r.choice(['Yes','No'],n,p=[.9,.1])})
    df['MultipleLines']=np.where(df.PhoneService=='No','No phone service',r.choice(['Yes','No'],n))
    for c in ['Partner','Dependents','PaperlessBilling']: df[c]=r.choice(['Yes','No'],n)
    for c in ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']: df[c]=np.where(df.InternetService=='No','No internet service',r.choice(['Yes','No'],n))
    df['PaymentMethod']=r.choice(['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'],n)
    df['MonthlyCharges']=np.round(np.clip(25+45*(df.InternetService=='Fiber optic')+25*(df.InternetService=='DSL')+r.normal(0,10,n),18,120),2)
    df['TotalCharges']=np.round(df.MonthlyCharges*df.tenure,2); df.loc[df.tenure==0,'TotalCharges']=np.nan
    z=-.9+1.1*(df.Contract=='Month-to-month')-.025*df.tenure+.65*(df.TechSupport=='No')+.018*(df.MonthlyCharges-50)+.4*(df.PaymentMethod=='Electronic check')+.25*df.SeniorCitizen
    df['Churn']=np.where(r.random(n)<1/(1+np.exp(-z)),'Yes','No'); path=ROOT/'data'/'demo.csv'; df.to_csv(path,index=False); return path
def load(dataset,path):
    df=pd.read_csv(path); df.columns=df.columns.str.strip().str.replace(r"\s+", " ", regex=True); num,cat=(IR_NUM,[]) if dataset=='iranian' else (TEL_NUM,TEL_CAT)
    missing=set(num+cat+['Churn'])-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    if 'customerID' in df and (df.customerID.isna().any() or df.customerID.duplicated().any()): raise ValueError('Missing or duplicate IDs')
    y=df.Churn.astype(str).str.strip().map({'Yes':1,'No':0,'1':1,'0':0,'1.0':1,'0.0':0})
    if y.isna().any() or y.nunique()!=2: raise ValueError('Invalid target')
    X=df[num+cat].copy()
    for c in num:
        original=X[c].replace(r'^\s*$',np.nan,regex=True); X[c]=pd.to_numeric(original,errors='coerce')
        if (original.notna() & X[c].isna()).any() or np.isinf(X[c]).any() or (X[c]<0).any() or X[c].isna().all(): raise ValueError(f'Invalid numeric column {c}')
    for c in cat:
        X[c]=X[c].map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else np.nan)
        if X[c].isna().all(): raise ValueError(f'Empty column {c}')
    audit=df[[c for c in ['gender','SeniorCitizen','Age Group','Age'] if c in df]].copy()
    return X,y.astype(int),audit,pd.util.hash_pandas_object(X,index=False).to_numpy(),num,cat
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('dataset',choices=['telco','iranian','demo','all']); a=p.parse_args()
    if a.dataset=='demo': print(demo())
    else:
        for d in (URLS if a.dataset=='all' else [a.dataset]): download(d)
