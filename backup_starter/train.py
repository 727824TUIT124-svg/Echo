import numpy as np,json,csv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
def scores(m,x):
    x=normalize((np.atleast_2d(x)-m['center'])/m['scale'])
    z=x@m['W'].T+m['b']
    p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    order=p.argsort(axis=1)
    return m['classes'][order[:,-1]],p.max(1),p.max(1)-np.sort(p)[:,-2],1-(x@m['centroids'].T).max(1)
def decide(m,x):
    y,p,g,d=scores(m,x)
    out=[]
    for label,prob,gap,dist in zip(y,p,g,d):
        if prob<m['floor']:status='unfamiliar_review'
        elif dist>m['threshold'] or gap<m['margin']:status='ambiguous'
        elif label in ('wind','rain','thunderstorm','engine'):status='noise'
        elif label=='empty':status='empty_frame'
        else:status='known'
        out.append(dict(status=status,closest_prediction=str(label),score=round(float(prob),4),distance=round(float(dist),4),score_floor=round(float(m['floor']),4),threshold=round(float(m['threshold']),4)))
    return out
def train(k):
    q=np.load(k+'_features.npz');X=q['X'].astype(float);meta=q['meta'];y,s,group=meta[:,1:4].T
    tr=s=='train';v=s=='val';test=s=='test';u=s=='unknown';ev=test|u
    assert all(len(set(s[group==g]))==1 for g in set(group))
    assert not set(y[u])&set(y[tr])
    center=X[tr].mean(0);scale=X[tr].std(0).clip(1e-5) if k=='frog' else np.ones(X.shape[1])
    x=normalize((X[tr]-center)/scale)
    clf=LogisticRegression(C=10,class_weight='balanced',max_iter=1000).fit(x,y[tr])
    m=dict(classes=clf.classes_,center=center,scale=scale,W=clf.coef_,b=clf.intercept_,
        centroids=normalize([x[y[tr]==c].mean(0) for c in clf.classes_]))
    _,vp,gap,d=scores(m,X[v])
    m.update(floor=np.quantile(vp,.10),threshold=np.quantile(d,.90),margin=np.quantile(gap,.05))
    if any(s=='proxy'):
        # Pick a review threshold on additional unfamiliar validation categories only.
        from sklearn.metrics import roc_curve
        cal=v|(s=='proxy')
        _,cp,_,_=scores(m,X[cal])
        fpr,tpr,t=roc_curve(s[cal]=='proxy',1-cp)
        j=np.argmax(tpr-fpr)
        if j>0:m['floor']=1-t[j]+1e-10
    np.savez_compressed(k+'_model.npz',**m)
    pred,p,g,dist=scores(m,X[ev]);a=decide(m,X[ev]);unknown=u[ev]
    with open(k+'_predictions.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['source','truth','group','split',*a[0].keys()])
        for r,b in zip(meta[ev],a):w.writerow([r[0],r[1],r[3],r[2],*b.values()])
    result=dict(task=k,proxy=int((s=='proxy').sum()),train=int(tr.sum()),validation=int(v.sum()),test_known=int(test.sum()),test_unfamiliar=int(u.sum()),
        held_out=sorted(set(y[u].tolist())),closed_macro_f1=f1_score(y[test],pred[~unknown],average='macro'),
        distance_auroc=roc_auc_score(unknown,dist),confidence_auroc=roc_auc_score(unknown,1-p),
        distance_unfamiliar_flagged=int(sum(dist[unknown]>m['threshold'])),distance_known_flagged=int(sum(dist[~unknown]>m['threshold'])))
    result.update(confidence_unfamiliar_flagged=int(sum(p[unknown]<m['floor'])),confidence_known_flagged=int(sum(p[~unknown]<m['floor'])))
    print(json.dumps(result,indent=2));json.dump(result,open(k+'_metrics.json','w'),indent=2)
    return result
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        for k in sys.argv[1:] or ['frog','audio','image']:train(k)
