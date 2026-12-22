import numpy as np,hashlib,functools
from data import fetch
from PIL import Image,ImageOps
from scipy import signal
import subprocess
models={
'image':('dino.onnx','https://huggingface.co/onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model.onnx','f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a'),
'audio':('yam.onnx','https://huggingface.co/zeropointnine/yamnet-onnx/resolve/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf/yamnet.onnx','1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19')}
@functools.lru_cache(None)
def encoder(kind):
    import onnxruntime as ort
    name,url,sha=models[kind];p=fetch(url,name)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError('Check file '+name+' before loading')
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    return ort.InferenceSession(name,opts,providers=['CPUExecutionProvider'])
def image(path):
    im=ImageOps.exif_transpose(Image.open(path)).convert('RGB').resize((224,224),Image.Resampling.BICUBIC)
    a=(np.asarray(im)/255.-[.485,.456,.406])/[.229,.224,.225]
    return encoder('image').run(None,{'pixel_values':a.transpose(2,0,1)[None].astype('float32')})[0][0,0]
def decode(path):
    import os
    return np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',os.path.abspath(path),'-t','300','-ac','1','-ar','16000','-f','f32le','-']),dtype='<f4')
def sound(x):
    x=np.pad(x,(0,max(0,16000-len(x))))
    return encoder('audio').run(['output_1'],{'waveform':x.astype('float32')})[0].mean(0)
def audio(path):return sound(decode(path))
