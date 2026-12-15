import numpy as np
from fastapi.testclient import TestClient
from churnguard import api
from churnguard.train import policy_threshold
from churnguard.data import ROOT,load

def test_threshold():
    y=np.array([0,1,1,0]); p=np.array([.1,.2,.8,.6]); t=policy_threshold(y,p,1,5); assert t==.2

def test_splits_disjoint():
    import pandas as pd
    X,y,a,g,*_=load('demo',ROOT/'data'/'demo.csv'); s=pd.read_csv(ROOT/'artifacts'/'demo'/'splits.csv'); assert len(s)==len(X); assert pd.DataFrame({'g':g,'s':s['split']}).groupby('g').s.nunique().max()==1

def test_api(tmp_path,monkeypatch):
    monkeypatch.setattr(api,'DB',tmp_path/'audit.db'); c=TestClient(api.app); assert c.get('/').status_code==200; assert c.get('/health').json()['trained']; s=c.get('/schema').json(); row={k:v['default'] for k,v in s['features'].items()}; r=c.post('/predict',json={'customers':[row]}); assert r.status_code==200,r.text; p=r.json()['predictions'][0]; assert 0<=p['probability']<=1; assert len(p['explanation'])==len(row); assert r.json()['synthetic']; assert c.post('/predict',json={'customers':[{}]}).status_code==422; bad=dict(row); bad['tenure']=-1; assert c.post('/predict',json={'customers':[bad]}).status_code==422; assert c.post('/predict',json={'customers':[]}).status_code==422; assert c.post('/drift',json={'customers':[row]}).status_code==200; r=c.post('/scenario',json={'customers':[row],'monthly_margin':40,'months':6,'effectiveness':0,'contact_cost':10,'capacity':1}); assert r.json()['targeted']==0; assert c.get('/report').json()['synthetic']
