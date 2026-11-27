"""Pair each isolated appearance with the identical target in the ten-person capture."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageDraw
from reference_assignment import reference_assignment

root = Path(__file__).resolve().parent
site = root.parents[1]/'site/6/ensemble-views'
output = site/'crowding'
output.mkdir(exist_ok=True)
conditions = ('shared','isolated')
frozen = {}
provenance = {}
for condition in conditions:
    run = root/f'pose-evaluation-{condition}'
    path = run/'rgb-grid-frozen.json'
    data = json.loads(path.read_text())
    mapping = json.loads((run/'images.json').read_text())
    frozen[condition] = {mapping[k]: v for k,v in data['rows'].items()}
    provenance[condition] = dict(model=data['model_sha256'], method=data['method'],
                                 predictions=hashlib.sha256(path.read_bytes()).hexdigest())
assert provenance['shared']['model'] == provenance['isolated']['model']
assert provenance['shared']['method'] == provenance['isolated']['method']
rows = []
totals = {c:Counter() for c in conditions}
for scene in sorted((root/'scenes').glob('*-10')):
    directories = [scene/f'blender-{c}' for c in conditions]
    crowded, alone = [json.loads((d/'report.json').read_text()) for d in directories]
    for key in ('tracks','materials'):
        assert crowded[key][:1]==alone[key] and len(crowded[key])==10
    assert crowded['source_sha256']==alone['source_sha256']
    names = alone['joints']
    assert crowded['joints']==names
    for first,second in zip(crowded['shots'],alone['shots'],strict=True):
        for key in ('view','tick','time_s','K','world_to_camera_cv','path'):
            assert first[key]==second[key]
        view,tick=first['view'],first['tick']
        panels=[]
        row=dict(scene=scene.name,view=view,tick=tick,time_s=first['time_s'],target=alone['tracks'][0]['id'])
        for condition,folder,shot in zip(conditions,directories,[first,second]):
            with np.load(folder/f'{view}.npz') as arrays:
                i,=np.flatnonzero(arrays['ticks']==tick)
                xy=arrays['uv_px'][i]
                world=arrays['joint_positions_world'][i,0]
            if condition=='shared':
                expected_world,expected_xy=world,xy[0]
            else:
                np.testing.assert_array_equal(world,expected_world)
                np.testing.assert_array_equal(xy[0],expected_xy)
            path=folder/shot['path']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==shot['sha256']
            poses=frozen[condition][str(path.relative_to(root))]
            pairs,lengths=reference_assignment(poses,xy,names)
            pose=next((poses[d] for d,p in pairs.items() if p==0),None)
            status={}
            wrists=xy[0,[names.index('left_wrist'),names.index('right_wrist')]]
            image=Image.open(path).convert('RGB')
            draw=ImageDraw.Draw(image)
            for side,joint in enumerate(('left_wrist','right_wrist')):
                x,y=wrists[side]
                color=['magenta','cyan'][side]
                draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
                if pose is None or joint not in pose:
                    status[joint]='unavailable'
                else:
                    pred=pose[joint]
                    dist=np.linalg.norm(wrists-pred,axis=1)
                    a,b=dist[[side,1-side]]<=.25*lengths[0]
                    status[joint]={ (True,True):'both',(True,False):'correct_only',(False,True):'opposite_only',(False,False):'neither'}[a,b]
                    x,y=pred
                    draw.line((x-4,y,x+4,y),fill=color,width=2)
                    draw.line((x,y-4,x,y+4),fill=color,width=2)
            totals[condition].update(status.values())
            totals[condition]['torso_matches']+=int(pose is not None)
            row[condition]=dict(matched=pose is not None,wrists=status)
            panels.append(image)
        pair=Image.new('RGB',(1280,480))
        for i,panel in enumerate(panels):pair.paste(panel,(i*640,0))
        filename=f'{scene.name}-{view}-{tick:04}.jpg'
        pair.save(output/filename,quality=90)
        row['image']=filename
        rows.append(row)
assert len(rows)==80
transitions=Counter((row['shared']['wrists'][j],row['isolated']['wrists'][j]) for row in rows for j in ('left_wrist','right_wrist'))
report=dict(provenance=provenance,appearances=80,reference_wrists=160,totals=totals,paired_wrist_counts=[
    dict(shared=a,isolated=b,count=n) for (a,b),n in sorted(transitions.items())],samples=rows)
(output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
with ZipFile(output/'isolated-captures.zip','w',ZIP_DEFLATED) as z:
    for directory in sorted((root/'scenes').glob('*-10/blender-isolated')):
        for path in sorted(directory.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(root))
    for name in ('images.json','rgb-grid-frozen.json'):
        z.write(root/'pose-evaluation-isolated'/name,'observer/'+name)
print(totals)
print(transitions)
