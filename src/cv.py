import pandas as pd, numpy as np, lightgbm as lgb, sys, json
from sklearn.model_selection import KFold
X=pd.read_parquet('Ftr.pq'); y=pd.read_parquet('y.pq').target.loc[X.index]
R=[f'RET_{i}' for i in range(1,21)]; V=[f'SIGNED_VOLUME_{i}' for i in range(1,21)]
base=[c for c in X.columns if c not in ('TS','ALLOCATION')]
def te(Xtr,ytr,Xap,m=200):
    s=(ytr>0).astype(float); df=pd.DataFrame({'a':Xtr.ALLOCATION.values,'s':s.values,'z':(ytr/Xtr.STD20).clip(-5,5).values})
    g=df.groupby('a'); n=g.size(); p=s.mean()
    enc=(g.s.sum()+m*p)/(n+m); encz=(g.z.sum())/(n+m)
    return Xap.ALLOCATION.map(enc).fillna(p).values, Xap.ALLOCATION.map(encz).fillna(0).values
def run(name,feats,obj='regression',target='raw',use_te=True,rounds=600,lr=0.02,leaves=15,folds=5,ret=False):
    dates=X.TS.unique(); oof=np.zeros(len(X)); accs=[]
    for k,(tr,va) in enumerate(KFold(folds,shuffle=True,random_state=0).split(dates)):
        mtr=X.TS.isin(dates[tr]).values
        Xa,Xb=X.loc[mtr,feats].copy(),X.loc[~mtr,feats].copy()
        if use_te:
            # inner OOF TE for train fold to avoid self-leak
            d_tr=dates[tr]; te_a=np.zeros((mtr.sum(),2)); idx=X.index[mtr]; Xt=X.loc[mtr]; yt=y[mtr]
            for a,b in KFold(5,shuffle=True,random_state=1).split(d_tr):
                mm=Xt.TS.isin(d_tr[a]).values
                e1,e2=te(Xt[mm],yt[mm],Xt[~mm]); te_a[~mm,0]=e1; te_a[~mm,1]=e2
            Xa['TE_P'],Xa['TE_Z']=te_a[:,0],te_a[:,1]
            Xb['TE_P'],Xb['TE_Z']=te(Xt,yt,X.loc[~mtr])
        ya=y[mtr]
        if target=='norm': lab=(ya/X.loc[mtr,'STD20']).clip(-5,5)
        elif target=='bin': lab=(ya>0).astype(int)
        else: lab=ya
        p=dict(objective=obj,learning_rate=lr,num_leaves=leaves,min_data_in_leaf=500,feature_fraction=0.7,
               bagging_fraction=0.7,bagging_freq=1,lambda_l2=10,verbosity=-1,num_threads=2,seed=k)
        m=lgb.train(p,lgb.Dataset(Xa,lab),rounds)
        pr=m.predict(Xb); 
        if target=='bin': pr=pr-0.5
        oof[~mtr]=pr; accs.append(((pr>0)==(y[~mtr]>0)).mean())
    acc=((oof>0)==(y>0)).mean()
    # per-date accuracy std -> noise level
    da=pd.Series((oof>0)==(y>0)).groupby(X.TS.values).mean()
    print(f'{name}: acc {acc*100:.2f}  folds {np.round(np.array(accs)*100,2)}  date-acc std {da.std()*100:.1f}',flush=True)
    if ret: return oof
if __name__=='__main__':
    bench=R+V+['MEDIAN_DAILY_TURNOVER','MEAN3','MEAN5','MEAN10','MEAN20','STD20','D_MEAN5','D_MEAN20']
    run('bench-ish',bench,use_te=False,rounds=500,lr=0.01,leaves=8)
    run('v1 norm',base,target='norm'); run('v1 bin',base,obj='binary',target='bin')
