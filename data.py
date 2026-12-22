from pathlib import Path
import csv,zipfile,json,random,collections,subprocess,concurrent.futures
def fetch(url,path):
    p=Path(path)
    if not p.exists():
        p.parent.mkdir(exist_ok=True,parents=True)
        tmp=str(p)+'.part'
        subprocess.run(['curl','-fsSL','--retry','2','--max-time','150',url,'-o',tmp],check=True)
        Path(tmp).replace(p)
    return p
def batch(rows):
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda r:fetch(*r),rows))
def camera():
    z=zipfile.ZipFile(fetch('https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip','labels.zip'))
    d=json.load(z.open(next(i for i in z.namelist() if i.endswith('.json'))))
    cats={c['id']:c['name'] for c in d['categories']}
    labels=collections.defaultdict(set)
    for a in d['annotations']: labels[a['image_id']].add(cats[a['category_id']])
    rows=[]; seen=set(); n=collections.Counter()
    random.Random(42).shuffle(d['images'])
    for im in d['images']:
        lab=labels[im['id']]
        if len(lab)!=1:continue
        name=next(iter(lab))
        if name not in ['bobcat','coyote','raccoon','empty','opossum','skunk','squirrel','rabbit'] or im['seq_id'] in seen or n[name]>=20: continue
        seen.add(im['seq_id']); k=n[name];n[name]+=1
        split=('proxy' if name in ('squirrel','rabbit') else 'unknown' if name in ['opossum','skunk','squirrel','rabbit'] else 'train' if k<12 else 'val' if k<16 else 'test')
        rows.append([im['file_name'],name,split,im['seq_id'],im['location'],im['date_captured']])
    print(n,flush=True)
    with open('images.csv','w',newline='') as f: csv.writer(f).writerows([['file','label','split','sequence','site','time']]+rows)
    batch([('https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/'+r[0],'photos/'+r[0]) for r in rows])
    return rows
def audio():
    root='https://raw.githubusercontent.com/karoldvl/ESC-50/master/'
    n=collections.Counter();rows=[]
    for r in csv.DictReader(fetch(root+'meta/esc50.csv','meta.csv').open()):
        c=r['category'];fold=int(r['fold']); key=c,fold
        if c not in 'dog rooster frog cow cat crow rain wind thunderstorm engine'.split() or n[key]>=4: continue
        n[key]+=1
        rows.append([r['filename'],c,'unknown' if c in ('cat','crow') else 'train' if fold<=3 else 'val' if fold==4 else 'test',r['src_file']])
    batch([(root+'audio/'+r[0],'clips/'+r[0]) for r in rows])
    return rows
def frogs():
    z=zipfile.ZipFile(fetch('https://archive.ics.uci.edu/static/public/406/anuran+calls+mfccs.zip','frogs.zip'))
    return list(csv.reader(z.read('Frogs_MFCCs.csv').decode().splitlines()))[1:]
if __name__=='__main__': camera()
