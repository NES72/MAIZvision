"""Train/evaluate a candidate; never publish weights to /cluster automatically."""
import argparse
import json
from pathlib import Path
import torch
import ultralytics
from ultralytics import YOLO
import yaml

p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('--device',default='cpu');p.add_argument('--weights',default='models/yolo11n.pt');p.add_argument('--epochs',type=int,default=40);a=p.parse_args()
root=a.dataset.resolve(); rows=json.loads((root/'provenance.json').read_text(encoding='utf8'))
if not rows or any(r['status']!='approved' or not r.get('reviewer') for r in rows):raise ValueError('Se requieren revisiones aprobadas')
cfg=yaml.safe_load((root/'data.yaml').read_text());cfg['path']=str(root); local=root/'data.runtime.yaml';local.write_text(yaml.safe_dump(cfg),encoding='utf8')
model=YOLO(a.weights);model.train(data=str(local),device=a.device,epochs=a.epochs,imgsz=416,batch=1,workers=0,seed=42,project='results/leaf_detector',name='candidate',exist_ok=False)
best=Path(model.trainer.best); candidate=YOLO(str(best)); metrics=candidate.val(data=str(local),split='test',device=a.device,imgsz=416,batch=1,workers=0,plots=True)
(best.parent.parent/'evaluation.json').write_text(json.dumps(dict(weights=str(best),torch=torch.__version__,ultralytics=ultralytics.__version__,test=metrics.results_dict),indent=1),encoding='utf8')
