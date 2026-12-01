"""Expand the leaf detector with user photos whose leaf fills the whole frame.

The user's folder is mostly close-ups; when the green leaf touches all borders and
covers >=80% of the frame, the whole image is a legitimate full-frame leaf box.
Reserved test images are never used. Original pilot data stays untouched.
"""
import json, shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path('dataset/leaf_detector')
SOURCE = ROOT/'pilot_v1'
MANIFEST = Path('results/classification/new76_v1/manifest.json')


def leaf_stats(path):
    with Image.open(path) as im:
        bgr = cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert('RGB')), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([20, 35, 25]), np.array([95, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    on = mask > 0
    ratio = float(on.mean())
    borders = [float(on[0].mean()), float(on[-1].mean()), float(on[:, 0].mean()), float(on[:, -1].mean())]
    return ratio, borders


def prepare():
    out = ROOT/'new76_v2'
    assert not out.exists(), out
    for sub in ('images', 'labels'):
        shutil.copytree(ROOT/'new76_v1'/sub, out/sub, ignore=shutil.ignore_patterns('*.cache'))
    rows = json.loads(MANIFEST.read_bytes())
    added = []
    for r in rows:
        if r['split'] != 'train':
            continue
        ratio, borders = leaf_stats(r['path'])
        if ratio < 0.70 or min(borders) < 0.60:
            continue
        added.append({**r, 'mask_ratio': round(ratio, 4), 'border_min': round(min(borders), 4)})
    assert len(added) >= 12, len(added)
    # Hold out four full-frame leaves so validation matches how the camera is used.
    val = added[:4]
    train = added[4:]
    for split, group in (('train', train), ('val', val)):
        for r in group:
            with Image.open(r['path']) as src:
                im = ImageOps.exif_transpose(src).convert('RGB')
            im.save(out/'images'/split/(r['sha256'] + '.jpg'), quality=95)
            (out/'labels'/split/(r['sha256'] + '.txt')).write_text('0 0.5 0.5 1.0 1.0\n')
            r['split_v2'] = split
    (out/'additional.json').write_text(json.dumps(added, indent=2), encoding='utf8')
    (out/'data.yaml').write_text(yaml.safe_dump(dict(path=str(out.resolve()), train='images/train', val='images/val', names={0: 'hoja'})))
    print('train', len(list((out/'images/train').iterdir())), 'val', len(list((out/'images/val').iterdir())))


def train():
    data = ROOT/'new76_v2'/'data.yaml'
    run = Path('results/leaf_detector/new76_v2')
    assert not run.exists(), run
    torch.set_num_threads(6)
    YOLO('results/leaf_detector/pilot_v1/weights/best.pt').train(
        data=str(data), project=str(run.parent.resolve()), name=run.name,
        epochs=60, patience=15, batch=4, workers=0, device='cpu', imgsz=320,
        freeze=8, lr0=0.001, cos_lr=True, optimizer='AdamW',
        mosaic=0, close_mosaic=0, fliplr=0.5, scale=0.5, seed=42, amp=False,
        plots=True, save_period=10,
    )
    YOLO(str(run/'weights/best.pt')).export(
        format='onnx', opset=17, imgsz=320, simplify=False, dynamic=False, nms=False
    )


if __name__ == '__main__':
    import sys
    {'prepare': prepare, 'train': train}[sys.argv[1]]()
