"""Prepare, visually review and export whole-leaf annotations (from repo root)."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path('dataset/leaf_detector')
QUEUE = ROOT / 'review.json'
SOURCE = 'https://universe.roboflow.com/detection-of-corn-crop-diseases-using-yolov8/maize-leaf-disease-dataset-zs2kf/dataset/5'


def save(rows):
    tmp = QUEUE.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf8'); tmp.replace(QUEUE)


def proposals(im):
    # Cheap alternative to running a foundation model on the 8 GB laptop.
    rgb = np.asarray(im.convert('RGB')); hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (18, 30, 24), (105, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(c) < .02 * im.width * im.height: continue
        x,y,w,h = cv2.boundingRect(c); boxes.append([x,y,x+w,y+h])
    return boxes


def prepare(limit):
    rows = json.loads(QUEUE.read_text(encoding='utf8')) if QUEUE.exists() else []
    existing = {r['group'] for r in rows}; hashes = {r['sha256'] for r in rows}
    with open('dataset/manifests/classification_manifest.csv', encoding='utf-8-sig') as f:
        data = list(csv.DictReader(f))
    for split in ['train','valid','test']:
        for cls in range(5):
            count = sum(r['source']==SOURCE and r['split']==split and r['class_id']==cls for r in rows)
            for r in sorted(data,key=lambda r:r['sha256']):
                if count>=limit: break
                if r['split']!=split or r['class_id']!=str(cls) or r['usable_for_training']!='1': continue
                p=Path(r['image_path']); group=p.name.lower().split('.rf.')[0]
                if group in existing or r['sha256'] in hashes: continue
                with Image.open(p) as im:
                    boxes=proposals(im); size=im.size
                rows.append(dict(path=p.as_posix(), group=group, split=split, class_id=cls,
                                 sha256=r['sha256'], size=size, source=SOURCE, license='CC BY 4.0',
                                 proposals=boxes, boxes=None, status='pending_review'))
                count+=1; existing.add(group); hashes.add(r['sha256'])
    save(rows); print('queue:', len(rows), dict(Counter(r['status'] for r in rows)))


def validate(boxes,w,h):
    return all(len(b)==4 and 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h for b in boxes)


def review(rows, reviewer):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import ImageTk
    todo=[r for r in rows if r['status']=='pending_review']; i=0; start=None; boxes=[]
    root=tk.Tk(); root.title('MaízVision · Revisión de hojas completas')
    label=tk.Label(root); label.pack(); canvas=tk.Canvas(root,width=800,height=540,bg='#222'); canvas.pack()
    def draw():
        canvas.delete('box'); sx=canvas.photo.width()/r['size'][0]; sy=canvas.photo.height()/r['size'][1]
        for a,b,c,d in boxes: canvas.create_rectangle(a*sx,b*sy,c*sx,d*sy,outline='yellow',width=2,tags='box')
    def show():
        nonlocal r,boxes,start
        if i==len(todo): root.destroy(); return
        r=todo[i]; start=None
        with Image.open(r['path']) as im:
            im=im.convert('RGB'); im.thumbnail((800,540)); canvas.photo=ImageTk.PhotoImage(im)
        canvas.delete('all'); canvas.create_image(0,0,anchor='nw',image=canvas.photo)
        boxes=list(r['proposals']); draw(); label.config(text=f"{i+1}/{len(todo)} · {Path(r['path']).name}\nArrastre para añadir. Para corregir, borre y redibuje. Rechace hojas truncadas.")
    def xy(e):
        w,h=r['size']; return [max(0,min(w,round(e.x*w/canvas.photo.width()))),max(0,min(h,round(e.y*h/canvas.photo.height())))]
    def press(e):
        nonlocal start
        start=xy(e)
    def release(e):
        if start is None: return
        x,y=xy(e); a,b=start; box=[min(a,x),min(b,y),max(a,x),max(b,y)]
        if validate([box],*r['size']): boxes.append(box); draw()
    def advance(status):
        nonlocal i
        if status=='approved' and not boxes and not messagebox.askyesno('Fondo negativo','¿Confirma que NO aparece ninguna hoja?'): return
        if status:
            r.update(status=status, boxes=list(boxes) if status=='approved' else None, reviewer=reviewer, reviewed_at=datetime.now(timezone.utc).isoformat()); save(rows)
        i+=1; show()
    r=None; canvas.bind('<Button-1>',press); canvas.bind('<ButtonRelease-1>',release)
    bar=tk.Frame(root);bar.pack()
    for name,fn in [('Borrar cajas',lambda:(boxes.clear(),draw())),('Deshacer',lambda:(boxes and boxes.pop(),draw())),('Aprobar',lambda:advance('approved')),('Rechazar',lambda:advance('rejected')),('Omitir',lambda:advance(None))]:
        tk.Button(bar,text=name,command=fn).pack(side='left')
    show()
    if todo: root.mainloop()


def export(rows,out):
    plan=json.loads((ROOT/'split_plan.json').read_text(encoding='utf8'))['assignments']
    if set(plan)!={r['sha256'] for r in rows}: raise ValueError('Actualizar la auditoría de particiones antes de exportar.')
    sources={}; effective=[]
    for r in rows:
        item=plan[r['sha256']]; split=item['split']
        if (item['source']!=r['source'] or item['group']!=r['group'] or
            sources.setdefault(r['source'],split)!=split): raise ValueError('Plan de procedencia incompatible.')
        effective.append(dict(r, original_split=r['split'], split=split))
    if set(sources.values())!={'train','valid','test'}:
        raise ValueError('No hay tres particiones independientes por procedencia. Se puede continuar la revisión.')
    rows=effective
    approved=[r for r in rows if r['status']=='approved']; hashes=set(); groups={}
    for r in approved:
        p=Path(r['path']); digest=hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(p) as im: size=list(im.size)
        if (digest!=r['sha256'] or digest in hashes or size!=list(r['size']) or not r.get('reviewer') or
            not validate(r['boxes'],*size) or r['split'] not in ('train','valid','test') or
            groups.setdefault(r['group'],r['split'])!=r['split']): raise ValueError(f'Revisión incompatible: {p}')
        hashes.add(digest)
    if {r['split'] for r in approved if r['boxes']}!={'train','valid','test'}:
        raise ValueError('Faltan hojas aprobadas en train/valid/test; no se creó el dataset.')
    out.mkdir(parents=True,exist_ok=False)
    for r in approved:
        split={'valid':'val'}.get(r['split'],r['split']); p=Path(r['path']); stem=r['sha256']; w,h=r['size']
        for sub in ('images','labels'): (out/sub/split).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,out/'images'/split/(stem+p.suffix.lower()))
        (out/'labels'/split/(stem+'.txt')).write_text(''.join(f'0 {(a+c)/(2*w):.8f} {(b+d)/(2*h):.8f} {(c-a)/w:.8f} {(d-b)/h:.8f}\n' for a,b,c,d in r['boxes']),encoding='ascii')
    shutil.copyfile(ROOT/'data.yaml',out/'data.yaml'); (out/'provenance.json').write_text(json.dumps(approved,indent=1),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); cmd=parser.add_subparsers(dest='action',required=True)
    cmd.add_parser('prepare').add_argument('--per-class-split',type=int,default=10)
    cmd.add_parser('review').add_argument('--reviewer',required=True)
    cmd.add_parser('export').add_argument('output',type=Path)
    args=parser.parse_args()
    if args.action=='prepare': prepare(args.per_class_split)
    elif args.action=='review': review(json.loads(QUEUE.read_text(encoding='utf8')),args.reviewer)
    else: export(json.loads(QUEUE.read_text(encoding='utf8')),args.output)
