"""Read the challenge CSVs from data/ and cache them as float32 parquet."""
import sys, pandas as pd, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else '../data/'
Xtr = pd.read_csv(D + 'X_train.csv', index_col='ROW_ID')
Xte = pd.read_csv(D + 'X_test.csv', index_col='ROW_ID')
y = pd.read_csv(D + 'y_train.csv', index_col='ROW_ID')
for c in Xtr.columns:
    if Xtr[c].dtype == np.float64:
        Xtr[c] = Xtr[c].astype(np.float32); Xte[c] = Xte[c].astype(np.float32)
Xtr.to_parquet('Xtr.pq'); Xte.to_parquet('Xte.pq'); y.to_parquet('y.pq')
