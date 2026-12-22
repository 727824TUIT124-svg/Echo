"""python custom.py audio extra.csv   (work in a separate copy)"""
import csv,sys,numpy as np
from features import image,audio
from train import train
k=sys.argv[1]
assert k in ('audio','image')
rows=list(csv.DictReader(open(sys.argv[2],encoding='utf-8-sig')))
meta=np.array([[r[c] for c in ['file','label','split','group']] for r in rows])
labels,s,g=meta[:,1:].T
assert set(s)<=set(['train','val','proxy','test','unknown'])
assert set(s)>={'train','val','test','unknown'}
assert len(set(labels[s=='train']))>=3
assert set(labels[s=='train'])==set(labels[s=='val'])==set(labels[s=='test'])
assert not(set(labels[s=='proxy']) & set(labels[s=='unknown']))
assert not(set(labels[s=='train']) & set(labels[np.isin(s,['proxy','unknown'])]))
assert all(len(set(s[g==i]))==1 for i in set(g))
X=[(image if k=='image' else audio)(r[0]) for r in meta]
np.savez_compressed(k+'_features.npz',X=X,meta=meta)
train(k)
