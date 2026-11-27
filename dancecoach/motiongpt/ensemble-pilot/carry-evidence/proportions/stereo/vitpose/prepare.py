from pathlib import Path
import json,hashlib,sys,shutil
from PIL import Image
here=Path(__file__).resolve().parent
root=here.parents[3]
out=Path(sys.argv[1])
rows=[]
for case,scene,source in [('travel','travel-scenes/travel-two','travel/inputs.json'),('orbit','crossing-scenes/orbit-two','crossing/dense-inputs.json')]:
    for s in json.loads((root/source).read_text()):
        t,v=s['tick'],s['view']
        rel=Path(case)/v/f'{t:04d}.png'
        path=root/scene/'blender-shared'/v/rel.name
        dest=out/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
        with Image.open(path) as im:
            w,h=im.size
        boxes=[]
        for p in s['poses']:
            xs,ys=zip(*p.values())
            x,y=(max(xs)+min(xs))/2,(max(ys)+min(ys))/2
            dx,dy=max(12,max(xs)-min(xs))*.65,max(12,max(ys)-min(ys))*.7
            l,u,r,b=max(0,x-dx),max(0,y-dy),min(w,x+dx),min(h,y+dy)
            assert r>l and b>u
            boxes.append([l,u,r-l,b-u])
        rows.append(dict(case=case,view=v,tick=t,path=str(rel),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),boxes=boxes))
(here/'boxes.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
