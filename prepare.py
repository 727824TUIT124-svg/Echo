import data,features,numpy as np
def prepare(kind):
    if kind=='frog':
        rows=data.frogs()
        groups={}
        for r in rows:groups.setdefault(r[-2],set()).add(int(r[-1]))
        def split(y,g):
            if y in ('ScinaxRuber','OsteocephalusOophagus'):return 'unknown'
            ids=sorted(groups[y])
            return 'test' if g==ids[-1] else 'val' if g==ids[-2] else 'train'
        X=np.array([r[:22] for r in rows],float)
        m=[[str(i),r[-2],split(r[-2],int(r[-1])),r[-1]] for i,r in enumerate(rows)]
    else:
        m=data.audio() if kind=='audio' else data.camera()
        X=[]
        for i,r in enumerate(m):
            if i%25==0:print(kind,i,'/',len(m),flush=True)
            X.append(features.audio('clips/'+r[0]) if kind=='audio' else features.image('photos/'+r[0]))
    np.savez_compressed(kind+'_features.npz',X=np.array(X,dtype='float32'),meta=np.array(m))
if __name__=='__main__':
    import sys
    for k in sys.argv[1:]:prepare(k)
