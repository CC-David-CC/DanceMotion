"""Capture supported preview-controlled waves on both builds for RGB observer evaluation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

root=Path(__file__).resolve().parents[1]
module=root/'motiongpt'
sys.path.insert(0,str(module/'standing-set/clearance-bank'))
from capture import capture

scores=module/'standing-set/chest-relative-d675-velocity0.125-preview60ms-step-support.json'
rows=[]
for pair in json.loads(scores.read_text()):
    sample=pair['candidate']
    if sample['skill']!='right-wave' or not pair['step_audit']['step_passed']:
        continue
    folder=module/sample['trial']
    trajectory=folder/'motion.npz'
    config=json.loads((folder/'report.json').read_text())
    destination=root/'dataset/preview-wave-60ms'/sample['build'].replace(' ','-')
    destination.mkdir(parents=True,exist_ok=True)
    provenance=dict(trajectory=str(trajectory.relative_to(root)),
                    trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
                    source_sha256=sample['source_sha256'],rig_sha256=sample['rig_sha256'],
                    arm_preview_ms=config['arm_preview_ms'],body_scale=config['body_scale'])
    capture(destination,trajectory,provenance,body_scale=config['body_scale'])
    output=destination/'capture'
    scene=json.loads((output/'scene.json').read_text())
    assert scene['source']==provenance
    observations=json.loads((output/'capture.json').read_text())
    assert {(r['view'],r['tick']) for r in observations}=={(v,t) for v in ('front','orbit') for t in range(12)}
    with np.load(trajectory) as sim,np.load(output/'mesh.npz') as rendered:
        for r,shot in zip(observations,scene['shots'],strict=True):
            t=shot['source_tick']
            assert (r['view'],r['tick'],r['time_s'])==(shot['view'],shot['tick'],sim['time_s'][t])
            np.testing.assert_array_equal(rendered['xyz'][r['tick'],0],sim['positions_y_up'][t][:,[0,2,1]]*[1,-1,1])
            image=output/r['view']/f"{r['tick']:04d}.png"
            assert hashlib.sha256(image.read_bytes()).hexdigest()==r['sha256']
    rows.append(dict(build=sample['build'],folder=str(output.relative_to(root)),images=len(observations),
                     projections=len(observations)*22,max_residual_px=max(r['max_joint_residual_px'] for r in observations),
                     **provenance))
if rows:
    (root/'dataset/preview-wave-60ms/inventory.json').write_text(json.dumps(rows,indent=2)+'\n')
    from PIL import Image,ImageDraw,ImageFont
    sheet=Image.new('RGB',(3*240,len(rows)*2*209),'#17212a')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    for i,row in enumerate(rows):
        camera_folder=root/row['folder']
        observations=json.loads((camera_folder/'capture.json').read_text())
        for j,view in enumerate(('front','orbit')):
            for k,tick in enumerate((1,3,6)):
                obs=next(r for r in observations if r['view']==view and r['tick']==tick)
                y=(i*2+j)*209
                with Image.open(camera_folder/view/f'{tick:04d}.png') as im:
                    sheet.paste(im.convert('RGB').resize((240,180),Image.Resampling.LANCZOS),(k*240,y))
                draw.text((k*240+5,y+183),f"{row['build']} · {view} · {obs['time_s']:.2f} s",font=font)
    sheet.save(root/'dataset/preview-wave-60ms/views.jpg',quality=92)
