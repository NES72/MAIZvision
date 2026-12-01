"""Replay pilot inputs and compare stage decisions. Run with the instrumented MPI service."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import requests

def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8011');p.add_argument('--name',default='context');a=p.parse_args()
    root=Path('results/leaf_detector'); old=json.loads((root/'pilot_v1/mpi_cases.json').read_bytes())
    cases=[(Path(i['path']),i['label'],i['response']) for i in old]
    cases.extend([(Path('.venv/Lib/site-packages/matplotlib/mpl-data/sample_data/grace_hopper.jpg'),'real_scene_no_leaf',{}),(root/'opencv-fruits-4.10.jpg','real_green_lime',{})]);out=root/'stage_regression';out.mkdir(exist_ok=True)
    rows=[]; seen=set()
    with requests.Session() as client:
        for path,label,baseline in cases:
            raw=path.read_bytes(); res=client.post(a.url+'/analyze',files={'image':(path.name,raw)},timeout=30);res.raise_for_status();v=res.json()
            assert v['filename']==path.name and v['frame_id'] not in seen;seen.add(v['frame_id']); why=v['reason']; det=v['detector_score']; maize=v['maize_score']; disease=v['disease_score']
            stage='quality' if det<0 else 'detector' if maize<0 else 'verification' if disease<0 else 'classification'
            assert (not v['valid'] or (stage=='classification' and v['leaf_roi_verified'] and v['bbox'] and maize>=.5)) and (v['valid'] or v['class_id']==-1)
            rows.append(dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),label=label,old_reason=baseline.get('reason'),old_class=baseline.get('class_name'),stage=stage,**{k:v[k] for k in ['frame_id','valid','reason','bbox','class_name','detector_score','maize_score','context_maize_score','disease_score','detector_ms','binary_ms','work_ms','wall_ms']}))
    with (out/(a.name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(Counter(r['reason'] for r in rows[:94]),'median',median(r['wall_ms'] for r in rows[:94]));print([r for r in rows if r['label']=='Strawberry leaf']);print([(r['label'],r['reason']) for r in rows[-2:]])

if __name__=='__main__':main()
