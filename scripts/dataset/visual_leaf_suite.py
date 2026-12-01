"""Generate a local contact sheet & manifest from real test images; no training output."""
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageOps

out=Path('dataset/leaf_detector/visual_suite'); out.mkdir(exist_ok=True)
rows=json.loads(Path('dataset/leaf_detector/review.json').read_text(encoding='utf8'))
names=['Roya','Mancha gris','Sana','Tizon','Rayado']; cases=[]
for i,name in enumerate(names):
    p=next(r['path'] for r in rows if r['split']=='test' and r['class_id']==i)
    cases.append((name,p,'original'))
with open('data/raw/leaf_verification/metadata/binary_manifest_v2.csv',encoding='utf-8-sig') as f:
    entries=list(csv.DictReader(f))
for label,source in [('Otra especie','plantdoc'),('Fondo auxiliar',None)]:
    for r in entries:
        if r['split']!='test' or (r['source']!=source if source else 'non_leaf' not in r['path']):continue
        try:
            with Image.open(r['path']) as im: im.load()
        except OSError:continue
        cases.append((label,r['path'],'original'));break
cases.append(('Borrosidad inducida',cases[2][1],'blur')); cases.append(('Hoja parcial inducida',cases[0][1],'crop'))
sheet=Image.new('RGB',(720,((len(cases)+2)//3)*190),'white'); draw=ImageDraw.Draw(sheet)
for i,(label,path,transform) in enumerate(cases):
    with Image.open(path) as src: im=src.convert('RGB')
    if transform=='blur': im=im.filter(ImageFilter.GaussianBlur(12))
    if transform=='crop': im=im.crop((0,0,im.width//2,im.height))
    im.save(out/f'{i:02d}.jpg',quality=93); thumb=ImageOps.contain(im,(234,160)); x=i%3*240;y=i//3*190;sheet.paste(thumb,(x,y));draw.text((x,y+162),label,fill='black')
sheet.save(out/'suite.jpg'); (out/'cases.json').write_text(json.dumps(cases,indent=1),encoding='utf8');print(len(cases),'cases',out)
