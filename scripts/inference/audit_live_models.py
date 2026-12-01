"""Evaluate exported CPU graphs; exclude shared hashes and known filename families."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def evaluate(samples, model, count):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model), opt, providers=['CPUExecutionProvider'])
    matrix = np.zeros((count, count), int)
    errors = Counter()
    for path, label in samples:
        try:
            with Image.open(path) as src:
                im = src.convert('RGB'); w, h = im.size
                w, h = (256, h*256//w) if w <= h else (w*256//h, 256)
                x, y = round((w-224)/2), round((h-224)/2)
                im = im.resize((w,h),Image.Resampling.BILINEAR).crop((x,y,x+224,y+224))
                a = (np.asarray(im)/255. - [.485,.456,.406])/[.229,.224,.225]
        except (OSError, ValueError) as err:
            errors[type(err).__name__] += 1
            continue
        logits = sess.run(None,{sess.get_inputs()[0].name:a.transpose(2,0,1)[None].astype('float32')})[0]
        matrix[label, logits.argmax()] += 1
    report = {'matrix_true_by_predicted':matrix.tolist(),'decode_errors':dict(errors)}
    if count==2:
        tp,fn,fp,tn=map(int,matrix.flat)
        report.update(precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),fpr=fp/max(fp+tn,1))
    return report


def family(p):
    return re.split(r'\.rf\.|_jpg\.rf', p.name.lower())[0]


if __name__=='__main__':
    base=Path('data/raw/leaf_verification/metadata')
    manifests=[rows(base/f) for f in ('binary_manifest.csv','binary_manifest_v2.csv')]
    def path(r): return Path(r['path'].replace('\\','/'))
    paths={path(r) for m in manifests for r in m}
    hashes={p:hashlib.sha256(p.read_bytes()).digest() for p in paths if p.is_file()}
    seen={hashes.get(path(r)) for m in manifests for r in m if r['split']!='test'}
    families={family(path(r)) for m in manifests for r in m if r['split']!='test'}
    test={path(r):int(r['label']!='HOJA_MAIZ') for r in manifests[1] if r['split']=='test' and path(r).is_file() and r['source'] in ('plantvillage','plantdoc')}
    common=[]
    for p,y in sorted(test.items()):
        if hashes[p] not in seen and family(p) not in families:
            common.append((p,y)); seen.add(hashes[p]); families.add(family(p))
    for version in ('onnx_export','onnx_export_v2'):
        print(version,json.dumps(evaluate(common,Path('results/leaf_verification')/version/'leaf_gate.onnx',2)),flush=True)
    m=rows('dataset/manifests/classification_manifest.csv')
    seen={r['sha256'] for r in m if r['split']!='test'}
    families={family(Path(r['image_path'])) for r in m if r['split']!='test'}
    test=[]
    for r in m:
        p=Path(r['image_path']); key=family(p)
        if r['split']=='test' and r['usable_for_training']=='1' and r['sha256'] not in seen and key not in families:
            test.append((p,int(r['class_id']))); seen.add(r['sha256']); families.add(key)
    print('disease',json.dumps(evaluate(test,next(Path('results/inference').glob('fase14*/model.onnx')),5)))
