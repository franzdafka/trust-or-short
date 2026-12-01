import sys
from cv import *
import cv
X=cv.X=pd.read_parquet('Ftr2.pq'); base=[c for c in X.columns if c not in ('TS','ALLOCATION')]
W=float(sys.argv[1]); KEY=sys.argv[2].split(',') if len(sys.argv)>2 else ['TS','GROUP']
T=pd.read_parquet('Fte2.pq'); sub=pd.read_csv('../data/sample_submission.csv',index_col='ROW_ID')
dates=X.TS.unique(); Xa=X[base].copy(); te_a=np.zeros((len(X),2))
for a,b in KFold(5,shuffle=True,random_state=1).split(dates):
    mm=X.TS.isin(dates[a]).values; e1,e2=te(X[mm],y[mm],X[~mm]); te_a[~mm,0]=e1; te_a[~mm,1]=e2
Xa['TE_P'],Xa['TE_Z']=te_a[:,0],te_a[:,1]
Xb=T[base].copy(); Xb['TE_P'],Xb['TE_Z']=te(X,y,T)
preds=[]
for obj,lab in [('regression',(y/X.STD20).clip(-5,5)),('binary',(y>0).astype(int))]:
    ps=[]
    for seed in range(3):
        p=dict(objective=obj,learning_rate=0.02,num_leaves=15,min_data_in_leaf=500,feature_fraction=0.7,
               bagging_fraction=0.7,bagging_freq=1,lambda_l2=10,verbosity=-1,num_threads=2,seed=seed)
        ps.append(lgb.train(p,lgb.Dataset(Xa,lab),600).predict(Xb))
    pr=np.mean(ps,0)-(0.5 if obj=='binary' else 0)
    preds.append(pr/pr.std()); np.save(f"te_{obj}.npy",pr); print(obj,'pos frac',(pr>0).mean(),flush=True)
s=pd.Series(preds[0]+preds[1],index=T.index)
if W>0: s=(1-W)*s+W*s.groupby([T[k] for k in KEY]).transform('mean')
out=pd.DataFrame({'prediction':(s.loc[sub.index]>0).astype(int)},index=sub.index)
out.to_csv('submission_v2.csv'); print(out.prediction.mean(), out.shape)
