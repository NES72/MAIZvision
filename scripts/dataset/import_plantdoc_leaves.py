"""Fetch a bounded stratified PlantDoc-Detection sample, pinned to a revision."""
import base64
import csv
import hashlib
import io
import json
from collections import defaultdict
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image
from review_leaves import QUEUE, ROOT, save, validate

REPO='pratikkayal/PlantDoc-Object-Detection-Dataset'
REV='4730a233a555b30ee98e0879c63ad25d82407455'
SOURCE='https://github.com/'+REPO


def fetch(name):
    try:
        with urlopen(f'https://raw.githubusercontent.com/{REPO}/{REV}/{quote(name)}',timeout=5) as f: return f.read()
    except OSError: pass
    with urlopen(f'https://api.github.com/repos/{REPO}/contents/{quote(name)}?ref={REV}', timeout=12) as f:
        obj=json.load(f)
    if obj.get('encoding')=='base64': return base64.b64decode(obj['content'])
    with urlopen(obj['download_url'],timeout=12) as f: return f.read()


if __name__=='__main__':
    rows=json.loads(QUEUE.read_text(encoding='utf8')); dest=ROOT/'plantdoc'; dest.mkdir(exist_ok=True)
    license_text=fetch('LICENSE.txt')
    if b'Attribution 4.0 International' not in license_text: raise ValueError('Revisar licencia del upstream')
    (dest/'LICENSE.txt').write_bytes(license_text)
    for part in ['train','test']:
        groups=defaultdict(list)
        for item in csv.DictReader(fetch(part+'_labels.csv').decode('utf-8-sig').splitlines()): groups[item['filename']].append(item)
        counts=defaultdict(int)
        for name,items in sorted(groups.items()):
            cls=items[0]['class']; limit=4 if 'corn' in cls.lower() else 1
            if counts[cls]>=limit: continue
            counts[cls]+=1; original=part.upper()+'/'+name
            if any(r.get('original')==original for r in rows): continue
            try:
                raw=fetch(original); digest=hashlib.sha256(raw).hexdigest()
                if any(r['sha256']==digest for r in rows): continue
                with Image.open(io.BytesIO(raw)) as im:
                    im.load(); w,h=im.size; suffix={'JPEG':'.jpg','PNG':'.png'}[im.format]
                if any(int(i['width'])!=w or int(i['height'])!=h for i in items): raise ValueError('dimensiones inconsistentes')
                boxes=[[int(i[k]) for k in ('xmin','ymin','xmax','ymax')] for i in items]
                if not validate(boxes,w,h): raise ValueError('coordenadas inconsistentes')
                p=dest/(digest+suffix); p.write_bytes(raw)
                group='plantdoc:'+name.casefold(); split='test' if part=='test' else ('valid' if int(hashlib.sha256(group.encode()).hexdigest()[:4],16)%5==0 else 'train')
                rows.append(dict(path=p.as_posix(),group=group,split=split,class_id=cls,sha256=digest,size=[w,h],source=SOURCE,license='CC BY 4.0',revision=REV,original=original,proposals=boxes,boxes=None,status='pending_review')); save(rows)
            except (OSError,ValueError,KeyError) as err: print('omitida',ascii(name),ascii(str(err)),flush=True)
        print(part,len(groups),'fotos en CSV;',len(counts),'clases muestreadas;',len(rows),'en cola',flush=True)
