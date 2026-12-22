# Group only queued items, without using the true labels.
import numpy as np,csv
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize
from train import decide
def clusters(k,eps=0.45):
    q=np.load(k+'_features.npz');m=np.load(k+'_model.npz')
    mask=np.isin(q['meta'][:,2],['test','unknown'])
    x=q['X'][mask];meta=q['meta'][mask]
    keep=np.array([d['status'] in ['unfamiliar_review','ambiguous'] for d in decide(m,x)])
    if not keep.any():print(k,"No review items");return
    x=normalize((x[keep]-m['center'])/m['scale'])
    lab=DBSCAN(eps=eps,min_samples=2,metric='cosine').fit_predict(x)
    with open(k+'_clusters.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['file','cluster','independent_sources'])
        for row,c in zip(meta[keep],lab):
            w.writerow([row[0],c,len(set(meta[keep][lab==c,3])) if c!=-1 else 1])
    print(k,len(lab),'queued',len(set(lab)-{-1}),'groups',sum(lab==-1),'unassigned')
if __name__=='__main__':
    for k in ('audio','image'):clusters(k)
