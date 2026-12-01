import pandas as pd, numpy as np, sys
X=pd.read_parquet('Ftr.pq',columns=['TS']); y=pd.read_parquet('y.pq').target.loc[X.index].values>0
z=lambda a:a/a.std()
def load(n):
    if '+' in n: a,b=n.split('+'); return z(np.load(f'oof_{a}.npy'))+z(np.load(f'oof_{b}.npy'))
    return np.load(f'oof_{n}.npy')
codes,uniq=pd.factorize(X.TS); n=np.bincount(codes)
def per_date(p): return np.bincount(codes,weights=((p>0)==y))
rng=np.random.default_rng(0); B=rng.integers(0,len(uniq),(5000,len(uniq)))
def acc_boot(c): return c[B].sum(1)/n[B].sum(1)
base=sys.argv[1]; cb=per_date(load(base))
print(f'{"model":28s} acc    95%CI(acc)        diff vs {base}   95%CI(diff)   P(diff>0)')
for m in sys.argv[1:]:
    c=per_date(load(m)); a=acc_boot(c); d=a-acc_boot(cb)
    print(f'{m:28s} {c.sum()/n.sum()*100:.2f}  [{np.percentile(a,2.5)*100:.2f},{np.percentile(a,97.5)*100:.2f}]  {(c.sum()-cb.sum())/n.sum()*100:+.2f}  [{np.percentile(d,2.5)*100:+.2f},{np.percentile(d,97.5)*100:+.2f}]  {(d>0).mean():.3f}')
# test-size simulation: spread of accuracy over random 120-date subsets
S=rng.integers(0,len(uniq),(5000,120)); c=per_date(load(sys.argv[-1]))
a=c[S].sum(1)/n[S].sum(1); print(f'\n{sys.argv[-1]} on random 120-date sets: mean {a.mean()*100:.2f}, std {a.std()*100:.2f}, 5-95% [{np.percentile(a,5)*100:.2f},{np.percentile(a,95)*100:.2f}], P(<50.79%)={(a<0.5079).mean():.2f}')
