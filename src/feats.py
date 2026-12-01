import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
R=[f'RET_{i}' for i in range(1,21)]; V=[f'SIGNED_VOLUME_{i}' for i in range(1,21)]
def build(X):
    X=X.copy(); F={}
    ret=X[R].values.astype(np.float64)
    sd=np.nanstd(ret,1)+1e-8; F['STD20']=sd
    F['STD5']=np.nanstd(ret[:,:5],1)+1e-8
    for k in [1,2,3,5,10,20]:
        F[f'MEAN{k}']=np.nanmean(ret[:,:k],1)
        F[f'Z{k}']=F[f'MEAN{k}']/sd*np.sqrt(k)
    for i in range(1,6): F[f'N_RET_{i}']=ret[:,i-1]/sd
    F['POSFRAC20']=(ret>0).mean(1); F['POSFRAC5']=(ret[:,:5]>0).mean(1)
    F['SKEW']=pd.DataFrame(ret).skew(1).values
    F['MAXDD']=(np.maximum.accumulate(np.cumsum(ret[:,::-1],1),1)-np.cumsum(ret[:,::-1],1)).max(1)/sd
    F['VOLRATIO']=F['STD5']/sd
    F['AC1']=np.array([np.corrcoef(r[:-1],r[1:])[0,1] for r in ret])
    sv=X[V].values.astype(np.float64)
    F['SV_MEAN5']=np.nanmean(sv[:,1:6],1); F['SV_MEAN20']=np.nanmean(sv,1)
    F['SV_STD']=np.nanstd(sv,1); F['SV_2_N']=(sv[:,1]-F['SV_MEAN20'])/(F['SV_STD']+1e-8)
    F['RETxSV']=np.nanmean(ret[:,1:6]*sv[:,1:6],1)
    F['SV1_NA']=np.isnan(sv[:,0]).astype(float)
    for k,v in F.items(): X[k]=v
    # cross-sectional features per date and per date-group
    cs=['RET_1','RET_2','RET_3','MEAN5','MEAN20','Z1','Z5','N_RET_1','STD20','SV_MEAN5']
    g=X.groupby('TS'); gg=X.groupby(['TS','GROUP'])
    for c in cs:
        X[f'D_{c}']=g[c].transform('mean'); X[f'DG_{c}']=gg[c].transform('mean')
        X[f'DM_{c}']=X[c]-X[f'D_{c}']; X[f'DGM_{c}']=X[c]-X[f'DG_{c}']
        X[f'RK_{c}']=g[c].rank(pct=True)
    X['D_STDRET1']=g['RET_1'].transform('std'); X['D_POS1']=g['RET_1'].transform(lambda s:(s>0).mean())
    X['DG_POS1']=gg['RET_1'].transform(lambda s:(s>0).mean())
    X['D_N']=g['RET_1'].transform('size')
    return X
if __name__=='__main__':
    for a,b in [('Xtr.pq','Ftr.pq'),('Xte.pq','Fte.pq')]:
        build(pd.read_parquet(a)).to_parquet(b); print(b)
