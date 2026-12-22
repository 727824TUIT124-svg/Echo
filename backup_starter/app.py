import streamlit as st
from pathlib import Path
from tempfile import TemporaryDirectory
from infer import predict,decode
import json
st.set_page_config(page_title='EchoTrace',layout='wide')
st.title('EchoTrace · Field review')
st.caption('Exploratory baseline • Each file is scored independently. Low confidence triggers review and does not establish a new species.')
with st.expander('Reference labels and experiment results'):
    import numpy as np
    for k in ['audio','image','frog']:
        st.write(k, np.load(k+'_model.npz')['classes'].tolist())
        st.json(json.load(open(k+'_metrics.json')))
files=st.file_uploader('Select observations',type=['wav','mp3','ogg','flac','m4a','jpg','jpeg','png','webp'],accept_multiple_files=True)
rows=[]
for f in files:
    st.subheader(f.name)
    with TemporaryDirectory() as d:
        ext=Path(f.name).suffix.lower()
        p=Path(d)/('input'+ext);p.write_bytes(f.getvalue())
        try:
            if ext in ['.png','.jpg','.jpeg','.webp']:st.image(f.getvalue(),width=380)
            else:
                st.audio(f.getvalue(),format=f.type)
                import matplotlib.pyplot as plt
                fig,ax=plt.subplots(figsize=(9,2))
                ax.specgram(decode(p)[:480000],Fs=16000,NFFT=512,noverlap=384,cmap='magma')
                ax.set(xlabel='Seconds (first 30 s)',ylabel='Hz')
                st.pyplot(fig);plt.close(fig)
            r=predict(p);st.dataframe(r)
            rows.extend([dict(file=f.name,**i) for i in r])
        except Exception as e:st.error(str(e))
if rows:st.download_button('Export review JSON',json.dumps(rows,indent=2),'review.json')
