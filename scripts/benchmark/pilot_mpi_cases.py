"""Probe the optional Docker MPI pilot (stored test frames, not a webcam)."""
import csv
import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

rows=json.loads(Path('dataset/leaf_detector/review.json').read_bytes())
cases=[(r['path'],str(r['class_id'])) for r in rows if r.get('original')]
with open('data/raw/leaf_verification/metadata/binary_manifest_v2.csv',encoding='utf-8-sig') as f:
    pv=[r for r in csv.DictReader(f) if r['source']=='plantvillage' and r['split']=='test']
cases += [(r['path'],'plantvillage-maize') for r in sorted(pv,key=lambda x:x['path'])[:48]]
cases += [(str(p),'suite') for p in sorted(Path('dataset/leaf_detector/visual_suite').glob('[0-9][0-9].jpg'))]
def probe(item):
    path,label=item; path=Path(path).as_posix()
    p=subprocess.run(['docker','compose','exec','-T','master','curl','-fsS','--max-time','20','-F','image=@/workspace/maizvision/'+path,'http://localhost:8011/analyze'],capture_output=True,text=True)
    return dict(path=path,label=label,response=json.loads(p.stdout) if p.returncode==0 else {'error':p.stderr})
with ThreadPoolExecutor(max_workers=2) as pool: reports=list(pool.map(probe,cases))
out=Path('results/leaf_detector/pilot_v1/mpi_cases.json');out.write_text(json.dumps(reports,indent=2),encoding='utf8')
from collections import Counter
print(Counter(x['response'].get('reason','error') for x in reports)); print([(x['path'],x['response'].get('class_name')) for x in reports if x['response'].get('valid')])
