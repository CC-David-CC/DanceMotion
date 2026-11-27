"""Use only JPEG colors, deployed full-image detections and calibrated cameras to pick a wrist."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[6]/'motiongpt/ensemble-pilot'))
from pair_views import intersect

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--captures',type=Path,default=here)
folder=parser.parse_args().captures
for take in ('right912small','wave914small'):
    capture=folder/take
    cam=json.loads((capture/'cameras.json').read_text())['views']
    data=folder/'observations'/take
    rows=json.loads((data/'room.json').read_text())
    frozen=[]
    for tick in sorted({r['tick'] for r in rows}):
        matrices=[]; samples=[]
        for view in ('front','oblique'):
            c=cam[view];ext=np.asarray(c['world_to_camera'])
            m=np.array(c['projection'])@(ext[tick] if ext.ndim==3 else ext)
            matrices.append(np.stack([(m[3]+m[0])*160,(m[3]-m[1])*160,m[3]]))
            rec=next(r for r in rows if r['tick']==tick and r['view']==view)['estimate']
            points=rec['points']
            rgb=np.asarray(Image.open(data/'room'/view/f'frame-{tick+1:04d}.jpg')).astype(int)
            r,g,b=rgb.transpose(2,0,1)
            y,x=np.where((r>110)&(b>100)&(r-g>65)&(b-g>55))
            center=np.array([np.mean(x),np.mean(y)]) if len(x)>=4 else None
            candidates={side:np.array(points[f'{side}_wrist'])*320 for side in ('left','right') if f'{side}_wrist' in points}
            selected=None
            if center is not None:
                distances=sorted((np.linalg.norm(p-center),s) for s,p in candidates.items())
                if distances and distances[0][0]<=18 and (len(distances)==1 or distances[1][0]-distances[0][0]>=8):
                    selected=distances[0][1]
            samples.append(dict(named=candidates.get('right'),assisted=candidates.get(selected),color=center,label=selected))
        row=dict(tick=tick,selected=[s['label'] for s in samples])
        for method in ('named','assisted','color'):
            xy=[s[method] for s in samples]
            world=intersect(matrices,xy) if all(p is not None for p in xy) else None
            row[method]=None if world is None else world.tolist()
        frozen.append(row)
    (capture/'marker-estimates.json').write_text(json.dumps(frozen,indent=2)+'\n')
