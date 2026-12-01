"""Read-only audit of review.json; write a separate export assignment."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path('dataset/leaf_detector')
PLANTDOC = 'https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset'
ROBOFLOW = 'https://universe.roboflow.com/detection-of-corn-crop-diseases-using-yolov8/maize-leaf-disease-dataset-zs2kf/dataset/5'


def fingerprints(image):
    tile = ImageOps.grayscale(image).resize((32, 32), Image.Resampling.LANCZOS)
    a = np.asarray(tile, dtype=np.float32)
    result = []
    for m in (a, np.fliplr(a)):
        for k in range(4):
            coeff = cv2.dct(np.ascontiguousarray(np.rot90(m, k)))[:8, :8].ravel()[1:]
            result.append(int.from_bytes(np.packbits(coeff > np.median(coeff)).tobytes(), 'big'))
    return result


if __name__ == '__main__':
    rows = json.loads((ROOT/'review.json').read_text(encoding='utf8'))
    source_splits = {PLANTDOC: 'train', ROBOFLOW: 'test'}
    prints = []; candidates = []; assignments = {}
    for r in rows:
        path = Path(r['path']); digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != r['sha256'] or digest in assignments: raise ValueError(f'Hash inesperado/duplicado: {path}')
        with Image.open(path) as im: hashes = fingerprints(im)
        for j, previous in enumerate(prints):
            distance = min((x ^ previous[0]).bit_count() for x in hashes)
            if distance <= 6:
                candidates.append({'a': rows[j]['sha256'], 'b': digest, 'distance': distance})
        prints.append(hashes)
        assignments[digest] = {'source': r['source'], 'group': r['group'], 'split': source_splits[r['source']]}
    # If a suspected duplicate or an explicitly shared capture group connects
    # the two archives, keep both archives together rather than leak that pair.
    groups = {}
    cross = any(assignments[p['a']]['source'] != assignments[p['b']]['source'] for p in candidates)
    for v in assignments.values():
        if groups.setdefault(v['group'], v['source']) != v['source']: cross = True
    if cross:
        for v in assignments.values(): v['split'] = 'train'
    plan = {'policy':'whole-source-v1', 'assignments':assignments, 'perceptual_candidates':candidates}
    (ROOT/'split_plan.json').write_text(json.dumps(plan, indent=1), encoding='utf8')
    print('original:', Counter(r['split'] for r in rows), 'effective:', Counter(v['split'] for v in assignments.values()))
    print('perceptual candidates:',len(candidates),'cross-source/group conflict:',cross)
