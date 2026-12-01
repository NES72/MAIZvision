"""Make a clearly labelled virtual-camera test fixture from a known MPI case."""
import json
from pathlib import Path
import cv2
import numpy as np
import requests

run=Path('results/leaf_detector/pilot_v1')
for item in json.loads((run/'mpi_cases.json').read_bytes()):
    if item['label']!='plantvillage-maize' or item['response'].get('class_name')!='Gray leaf spot':continue
    image=cv2.imdecode(np.fromfile(item['path'],dtype=np.uint8),cv2.IMREAD_COLOR)
    frame=cv2.resize(image,(480,480));frame=cv2.copyMakeBorder(frame,0,0,80,80,cv2.BORDER_REPLICATE)
    _,jpg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,75]); result=requests.post('http://127.0.0.1:8011/analyze',files={'image':('fixture.jpg',jpg.tobytes())},timeout=20).json()
    if result.get('class_name')!='Gray leaf spot' or not result.get('leaf_roi_verified'):continue
    yuv=cv2.cvtColor(frame,cv2.COLOR_BGR2YUV_I420).tobytes();out=run/'virtual_camera.y4m'
    with out.open('wb') as f:
        f.write(b'YUV4MPEG2 W640 H480 F10:1 Ip A1:1 C420jpeg\n');f.write((b'FRAME\n'+yuv)*10)
    (run/'fixture.json').write_text(json.dumps({'source':item['path'],'response':result},indent=2));print(out);break
else: raise SystemExit('No matching fixture')
