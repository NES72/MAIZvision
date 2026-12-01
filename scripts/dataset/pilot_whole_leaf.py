"""Small transfer-learning experiment; keep human review and production models intact."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from PIL import Image
import yaml

ROOT = Path('dataset/leaf_detector')
DATA = ROOT/'pilot_v1'
RUN = Path('results/leaf_detector/pilot_v1')
# Visually screened from the approved overlays. Preserve original coordinates;
# use single-instance crops for cluttered scenes instead of labelling other leaves background.
SELECTION = {'b1b33283': ('train',[0]), '262ba9c2': ('train',[0,3]),
             'a9336d6d': ('train',[1,4]), '042c494d': ('train',[0,1]),
             'af89fc57': ('val',[0])}

def prepare():
    records=json.loads((ROOT/'review.json').read_bytes()); DATA.mkdir(exist_ok=False)
    ledger=[]
    for r in records:
        digest=r['sha256']; choice=SELECTION.get(digest[:8]); record={k:r[k] for k in ('sha256','source','group','path','license','class_id','status')};ledger.append(record)
        if not choice:
            record['reason']=('rejected by reviewer' if r['status']!='approved' else 'reserved Roboflow; incomplete leaf coverage not certified' if 'roboflow' in r['source'] else 'not selected: completeness or exhaustive coverage uncertain');continue
        split,indices=choice; record.update(split=split, selected_boxes=indices)
        assert r['status']=='approved' and hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==digest
        with Image.open(r['path']) as src:
            im=src.convert('RGB'); w,h=im.size
            for i in indices:
                a,b,c,d=r['boxes'][i]; mx=int((c-a)*.20); my=int((d-b)*.20)
                left,top,right,bottom=(max(0,a-mx),max(0,b-my),min(w,c+mx),min(h,d+my)) if len(r['boxes'])>1 else (0,0,w,h)
                W,H=right-left,bottom-top; stem=f'{digest}_{i}'; labels=DATA/'labels'/split; images=DATA/'images'/split
                labels.mkdir(parents=True,exist_ok=True); images.mkdir(parents=True,exist_ok=True)
                im.crop((left,top,right,bottom)).save(images/(stem+'.jpg'),quality=95)
                (labels/(stem+'.txt')).write_text(f'0 {(a+c-2*left)/(2*W)} {(b+d-2*top)/(2*H)} {(c-a)/W} {(d-b)/H}\n')
    (DATA/'manifest.json').write_text(json.dumps(ledger,indent=2),encoding='utf8')
    (DATA/'data.yaml').write_text(yaml.safe_dump(dict(path=str(DATA.resolve()),train='images/train',val='images/val',names={0:'hoja'})),encoding='utf8')
    print(Counter(x.get('split','excluded') for x in ledger))

def train():
    import os
    os.environ['OMP_NUM_THREADS']='2'; os.environ['ULTRALYTICS_OFFLINE']='true'
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2); start=time.monotonic(); assert not RUN.exists()
    YOLO('models/yolo11n.pt').train(data=str(DATA/'data.yaml'),project=str(RUN.parent.resolve()),name=RUN.name,device='cpu',epochs=25,patience=12,imgsz=320,batch=2,workers=0,seed=42,freeze=10,mosaic=0,close_mosaic=0,amp=False,optimizer='AdamW',lr0=.001,plots=True,save_period=5)
    (RUN/'duration_seconds.txt').write_text(str(time.monotonic()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train']);args=p.parse_args(); {'prepare':prepare,'train':train}[args.action]()
