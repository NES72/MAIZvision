"""Add visually inspected maize instances to the pilot, retaining source groups."""
import json, shutil
from pathlib import Path
import yaml
from PIL import Image, ImageOps
import torch
from ultralytics import YOLO

base=Path('dataset/leaf_detector/pilot_v1'); out=base.parent/'new76_v1';out.mkdir(exist_ok=False)
for sub in ('images','labels'):shutil.copytree(base/sub,out/sub,ignore=shutil.ignore_patterns('*.cache'))
rows=json.loads(Path('results/classification/new76_v1/manifest.json').read_bytes());ledger=[]
# x1,y1,x2,y2 in the reviewed thumbnails. Only a near-complete, traceable leaf per crop.
for name,thumb,box in [('images.JPG',(295,164),(34,100,263,143)),('EFEF.JPG',(289,217),(94,72,183,207))]:
    r=next(r for r in rows if r['label']==2 and Path(r['path']).name==name);assert r['split']=='train'
    with Image.open(r['path']) as src: im=ImageOps.exif_transpose(src).convert('RGB')
    w,h=im.size;a,b,c,d=[round(z*n/m) for z,n,m in zip(box,(w,h,w,h),thumb*2)];dx=(c-a)//4;dy=(d-b)//4
    l,t,R,B=max(0,a-dx),max(0,b-dy),min(w,c+dx),min(h,d+dy);W,H=R-l,B-t
    im.crop((l,t,R,B)).save(out/'images/train'/(r['sha256']+'.jpg'),quality=95)
    (out/'labels/train'/(r['sha256']+'.txt')).write_text(f'0 {(a+c-2*l)/(2*W)} {(b+d-2*t)/(2*H)} {(c-a)/W} {(d-b)/H}\n');ledger.append(dict(**r,box=[a,b,c,d],crop=[l,t,R,B]))
(out/'additional.json').write_text(json.dumps(ledger,indent=2));(out/'data.yaml').write_text(yaml.safe_dump(dict(path=str(out.resolve()),train='images/train',val='images/val',names={0:'hoja'})))
torch.set_num_threads(2);run=Path('results/leaf_detector/new76_v1');assert not run.exists();y=YOLO('results/leaf_detector/pilot_v1/weights/best.pt');y.train(data=str(out/'data.yaml'),project=str(run.parent.resolve()),name=run.name,epochs=18,patience=8,batch=2,workers=0,device='cpu',imgsz=320,freeze=10,lr0=.0005,optimizer='AdamW',mosaic=0,close_mosaic=0,seed=42,amp=False);YOLO(str(run/'weights/best.pt')).export(format='onnx',opset=17,imgsz=320,simplify=False,dynamic=False,nms=False)
