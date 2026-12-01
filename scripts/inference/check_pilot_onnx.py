"""Compare raw candidate boxes and scores on identical letterboxed inputs."""
import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

run=Path('results/leaf_detector/pilot_v1'); weights=run/'weights'; torch.set_num_threads(2)
net=YOLO(str(weights/'best.pt')).model.float().eval().fuse(); opt=ort.SessionOptions();opt.intra_op_num_threads=1
session=ort.InferenceSession(str(weights/'best.onnx'),opt,providers=['CPUExecutionProvider']); rows=[]
for p in sorted(Path('dataset/leaf_detector/visual_suite').glob('[0-9][0-9].jpg')):
    rgb=LetterBox((320,320),auto=False)(image=cv2.imread(str(p)))[:,:,::-1]; x=np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255
    with torch.no_grad(): a=net(torch.from_numpy(x))[0].numpy()
    b=session.run(None,{session.get_inputs()[0].name:x})[0]; assert a.shape==b.shape==(1,5,2100)
    delta=np.abs(a-b); rows.append(dict(image=p.name,box_max_px=float(delta[:,:4].max()),score_max=float(delta[:,4].max()),score=float(b[0,4].max())))
assert len(rows)==9 and all(r['box_max_px']<.02 and r['score_max']<1e-4 for r in rows)
(run/'parity.json').write_text(json.dumps(rows,indent=2));print(rows)
