from features import image,decode,sound
from train import decide
from pathlib import Path
import numpy as np,json
def predict(path):
    if Path(path).suffix.lower() in ('.jpg','.jpeg','.png','.webp','.bmp'):
        return decide(np.load('image_model.npz'),[image(path)])
    x=decode(path)
    if not len(x):raise ValueError('Empty audio')
    out=[];m=np.load('audio_model.npz')
    for i in range(0,len(x),80000):
        a=x[i:i+80000];b=decide(m,[sound(a)])[0]
        b.update(start=i/16000,end=(i+len(a))/16000)
        if len(a)<16000 or np.max(np.abs(a))<1e-4:b['status']='ambiguous'
        out.append(b)
    return out
if __name__=='__main__':
    import sys
    print(json.dumps(predict(sys.argv[1]),indent=2))
