import sys, pandas as pd, numpy as np, lightgbm as lgb, cv
from cv import te
cv.X=pd.read_parquet('Ftr2.pq'); X=cv.X; y=cv.y
old=cv.base; new=[c for c in X.columns if c not in ('TS','ALLOCATION')]
R=[f'RET_{i}' for i in range(1,21)]; V=[f'SIGNED_VOLUME_{i}' for i in range(1,21)]
bench=R+V+['MEDIAN_DAILY_TURNOVER','MEAN3','MEAN5','MEAN10','MEAN20','STD20','D_MEAN5','D_MEAN20']
jobs={'bench':lambda:cv.run('bench',bench,use_te=False,rounds=500,lr=0.01,leaves=8,ret=True),
 'new_norm':lambda:cv.run('new_norm',new,target='norm',ret=True),
 'new_bin':lambda:cv.run('new_bin',new,obj='binary',target='bin',ret=True),
 'oldnoTE_norm':lambda:cv.run('oldnoTE_norm',old,target='norm',use_te=False,ret=True),
 'oldnoTE_bin':lambda:cv.run('oldnoTE_bin',old,obj='binary',target='bin',use_te=False,ret=True)}
for j in sys.argv[1:]: np.save(f'oof_{j}.npy',jobs[j]())
