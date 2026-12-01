"""Local experiment with folder labels. Run from repo root, prepare -> train -> probe."""
import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

OUT=Path('results/classification/new76_v1')
CLASSES=['roya_comun','mancha_gris','hoja_sana','tizon_foliar','virus_del_rayado']
ORIG=Path('models/classification/mobilenetv3s_224_bs8_seed42_20261110_035002/best.pt')

def save(name,data): (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def load(name): return json.loads((OUT/name).read_bytes())
def rgb(p):
    with Image.open(p) as im: return ImageOps.exif_transpose(im).convert('RGB')

def prepare():
    OUT.mkdir(exist_ok=False); rows=[]; hashes=[]; parents=[]
    def root(i):
        while i!=parents[i]: i=parents[i]
        return i
    for i,p in enumerate(sorted(p for p in Path('data/nuevas_hojas').rglob('*') if p.is_file())):
        im=rgb(p); g=np.asarray(im.convert('L').resize((32,32)),np.float32); signatures=[]
        for m in (g,np.fliplr(g)):
            f=cv2.dct(np.ascontiguousarray(m))[:8,:8].ravel()[1:];signatures.append(np.packbits(f>np.median(f)))
        parents.append(i)
        for j,prev in enumerate(hashes):
            if min(np.unpackbits(a^prev[0]).sum() for a in signatures)<=8: parents[root(i)]=root(j)
        hashes.append(signatures);rows.append(dict(path=str(p),label=CLASSES.index(p.parent.name),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    # Named series and duplicates observed on the indexed contact sheet (same ordered paths).
    assert len(rows)==76 and Path(rows[44]['path']).name.startswith('Maiz-Puccinia')
    for a,b in [(3,4),(35,47),(41,44)]:parents[root(a)]=root(b)
    excluded={root(i) for i in (3,4,14,40,41,42,44,46,49,51,52)}
    rng=random.Random(42)
    for label in range(5):
        groups=sorted({root(i) for i,r in enumerate(rows) if r['label']==label and root(i) not in excluded});rng.shuffle(groups)
        nt=max(2,round(len(groups)*.22));nv=max(1,round(len(groups)*.15))
        for i,r in enumerate(rows):
            if r['label']!=label:continue
            r['group']=root(i);r['split']='excluded' if root(i) in excluded else 'test' if root(i) in groups[:nt] else 'valid' if root(i) in groups[nt:nt+nv] else 'train'
    assert len({(r['group'],r['split']) for r in rows})==len(set(parents[i] if parents[i]==i else root(i) for i in range(len(rows))))
    save('manifest.json',rows);print(Counter(r['split'] for r in rows))

def probe(url,name):
    records=[]
    with requests.Session() as s:
        for r in load('manifest.json'):
            im=rgb(r['path']);b=io.BytesIO();im.save(b,format='JPEG',quality=92)
            resp=s.post(url+'/analyze',files={'image':(r['sha256']+'.jpg',b.getvalue())},timeout=30);resp.raise_for_status();v=resp.json();assert v['filename']==r['sha256']+'.jpg'
            records.append(dict(**r,result=v))
    save(name+'.json',records)
    for split in ['all','test']:print(split,Counter((r['result']['reason'] if not r['result']['valid'] else 'correct' if r['result']['class_id']==r['label'] else 'incorrect') for r in records if split=='all' or r['split']==split))

def train():
    import torch
    from torchvision import transforms as T,models
    torch.manual_seed(42);torch.set_num_threads(2);model=models.mobilenet_v3_small(num_classes=5);ck=torch.load(ORIG,map_location='cpu',weights_only=False);model.load_state_dict(ck['model_state_dict']);model.eval();print(ck['class_names'])
    trans=T.Compose([T.Resize(256,antialias=True),T.CenterCrop(224),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])]); head=model.classifier[-1]; model.classifier[-1]=torch.nn.Identity()
    def embed(rows):
        with torch.no_grad(): return torch.cat([model(torch.stack([trans(rgb(r['path'])) for r in rows[i:i+4]])) for i in range(0,len(rows),4)]),torch.tensor([r['label'] for r in rows])
    data=load('manifest.json');hist=list(csv.DictReader(open('dataset/manifests/classification_manifest.csv',encoding='utf-8-sig'))); replay=[]
    for c in range(5):
        subset=sorted([r for r in hist if r['class_id']==str(c) and r['split']=='train' and r['usable_for_training']=='1'],key=lambda r:r['sha256']);replay.extend(dict(path=r['image_path'],label=c) for r in subset[:40])
    x,y=embed([r for r in data if r['split']=='train']); h,hy=embed(replay);v,vy=embed([r for r in data if r['split']=='valid']); weights=1/y.bincount(minlength=5).float();opt=torch.optim.AdamW(head.parameters(),lr=.0005);best=None;track=[]
    for epoch in range(61):
        if epoch:
            opt.zero_grad();loss=torch.nn.functional.cross_entropy(head(x),y,weight=weights)+torch.nn.functional.cross_entropy(head(h),hy);loss.backward();opt.step()
        with torch.no_grad(): val=torch.nn.functional.cross_entropy(head(v),vy).item();track.append(val)
        if best is None or val<best[0]:best=(val,epoch,{k:t.detach().clone() for k,t in head.state_dict().items()})
    test=[r for r in data if r['split']=='test'];t,ty=embed(test);head.load_state_dict({k.split('classifier.3.')[1]:a for k,a in ck['model_state_dict'].items() if k.startswith('classifier.3.')});base=head(t).argmax(1);head.load_state_dict(best[2]);cand=head(t).argmax(1);model.classifier[-1]=head
    save('evaluation.json',dict(epoch=best[1],val_loss=track,test=[dict(path=r['path'],label=int(l),old=int(o),candidate=int(n)) for r,l,o,n in zip(test,ty,base,cand)]));print('test',int((base==ty).sum()),int((cand==ty).sum()),len(test),'epoch',best[1]);torch.save(dict(model_state_dict=model.state_dict(),class_names=ck['class_names']),OUT/'candidate.pt');torch.onnx.export(model,torch.zeros(1,3,224,224),str(OUT/'candidate.onnx'),opset_version=17,input_names=['input'],output_names=['logits'],dynamo=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train','probe']);p.add_argument('--url',default='http://127.0.0.1:8011');p.add_argument('--name',default='baseline');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='probe':probe(a.url,a.name)
    else:train()
