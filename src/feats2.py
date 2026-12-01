import pandas as pd, numpy as np
R=[f'RET_{i}' for i in range(1,21)]; V=[f'SIGNED_VOLUME_{i}' for i in range(1,21)]
def add(X):
    X=X.copy(); r=X[R].values.astype(np.float64); F={}
    # market & group (leave-one-out) series per date, for every lag i
    g=X.groupby('TS'); gg=X.groupby(['TS','GROUP'])
    S=g[R].transform('sum').values; N=g[R].transform('count').values
    SG=gg[R].transform('sum').values; NG=gg[R].transform('count').values
    mkt=(S-r)/np.maximum(N-1,1); grp=np.where(NG>1,(SG-r)/np.maximum(NG-1,1),mkt)
    def stats(f,pre):
        fc=f-f.mean(1,keepdims=True); rc=r-r.mean(1,keepdims=True)
        var=(fc**2).sum(1)+1e-12; beta=(fc*rc).sum(1)/var
        corr=(fc*rc).sum(1)/np.sqrt(var*((rc**2).sum(1)+1e-12))
        res=r-beta[:,None]*f; sd=res.std(1)+1e-8
        F[pre+'BETA']=beta; F[pre+'CORR']=corr; F[pre+'IVOL']=sd/(r.std(1)+1e-8)
        for k in [1,2,3,5,10,20]: F[pre+f'RMOM{k}']=res[:,:k].mean(1)/sd*np.sqrt(k)
        F[pre+'RAC1']=np.array([np.corrcoef(a[:-1],a[1:])[0,1] for a in res])
        F[pre+'RES1_RAW']=res[:,0]
        return res
    stats(mkt,'M_'); stats(grp,'G_')
    # market/group own history features (common across allocations of a date)
    for nm,f in [('MK',mkt),('GR',grp)]:
        sd=f.std(1)+1e-8
        for k in [1,3,5,20]: F[f'{nm}_Z{k}']=f[:,:k].mean(1)/sd*np.sqrt(k)
    # return x volume
    sv=X[V].values.astype(np.float64)[:,1:]; rr=r[:,1:]
    svc=sv-np.nanmean(sv,1,keepdims=True); rc=rr-rr.mean(1,keepdims=True)
    F['RV_CORR']=np.nansum(svc*rc,1)/np.sqrt(np.nansum(svc**2,1)*np.nansum(rc**2,1)+1e-12)
    absv=np.abs(sv); med=np.nanmedian(absv,1,keepdims=True); hi=absv>med
    sd=r.std(1)+1e-8
    F['RET_HIVOL']=np.nanmean(np.where(hi,rr,np.nan),1)/sd; F['RET_LOVOL']=np.nanmean(np.where(~hi,rr,np.nan),1)/sd
    F['RET_HI_LO']=F['RET_HIVOL']-F['RET_LOVOL']
    F['SIGNAGREE']=np.nanmean(np.sign(rr)==np.sign(sv),1)
    for k,v in F.items(): X[k]=v
    for c in ['M_RMOM1','M_RMOM5','G_RMOM1','G_RMOM5','M_BETA']: X['RK_'+c]=X.groupby('TS')[c].rank(pct=True)
    return X
if __name__=='__main__':
    import warnings; warnings.filterwarnings('ignore')
    for a,b in [('Ftr.pq','Ftr2.pq'),('Fte.pq','Fte2.pq')]: add(pd.read_parquet(a)).to_parquet(b); print(b)
