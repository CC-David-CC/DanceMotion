"""Measure sensitivity of ViTPose wrist localization to four small person-box translations."""
import argparse
import hashlib
import json
import shutil
import subprocess

import numpy as np
from score_preview_wave import folder,score_views

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--wave482',action='store_true')
parser.add_argument('--hold-box',action='store_true',help='Reuse a unique detection for up to one second after loss on the same stationary camera.')
args=parser.parse_args()
if args.wave482:
    folder=folder.parent/'wrist-patch-refiner/held-out-wave-482'
base=folder/'person-detector'
experiment='box-stability-hold1s' if args.hold_box else 'box-stability'
out=base/experiment
out.mkdir(exist_ok=True)
fractions=[(0,0),(-.05,0),(.05,0),(0,-.05),(0,.05)]
manifest=[]
source_items=json.loads((base/'boxes.json').read_text())
sample_times={}
if args.hold_box:
    for case in {r['case'] for r in source_items}:
        for shot in json.loads((folder/case/'capture/capture.json').read_text()):
            sample_times[case,shot['view'],shot['tick']]=shot['time_s']
previous={}
for item in source_items:
    boxes=[]
    proposal=item['boxes']
    donor=None
    if args.hold_box:
        stream=item['case'],item['view']
        tick=item['tick']
        stamp=sample_times[*stream,tick]
        last=previous.get(stream)
        if last:
            assert tick>last[0] and stamp>last[1]
        if len(proposal)==1:
            previous[stream]=(tick,stamp,proposal)
        elif proposal:
            previous.pop(stream,None)
        elif last and stamp-last[1]<=1:
            donor=last[0]
            proposal=last[2]
    if len(proposal)==1:
        x,y,w,h=proposal[0]
        boxes=[[x+dx*w,y+dy*h,w,h] for dx,dy in fractions]
    manifest.append(dict(item,boxes=boxes,donor_tick=donor) if args.hold_box else dict(item,boxes=boxes))
(out/'boxes.json').write_text(json.dumps(manifest))
(out/'protocol.json').write_text(json.dumps(dict(translations_box_fraction=fractions,maximum_box_hold_s=1 if args.hold_box else 0,
    required_wrist_confidence=.2,max_shift_from_original_px=3,
    aggregation='Coordinate-wise median of five wrist estimates, all five required.',
    stereo_max_residual_px=3,world_accuracy_cm=5),indent=2)+'\n')
shutil.copyfile(base/'infer.py',out/'infer.py')
remote=f'dancecoach-vision/{folder.name}-{experiment}'
subprocess.run(['rsync','-rt',str(base/'rgb'),str(out/'boxes.json'),str(out/'infer.py'),'llm-60:'+remote+'/'],check=True)
subprocess.run(['ssh','llm-60',f'cd {remote} && PYTHONPATH=$HOME/dancecoach-vision/deps HF_HUB_DISABLE_PROGRESS_BARS=1 ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
subprocess.run(['scp','llm-60:'+remote+'/predictions.json',str(out/'predictions.json')],check=True)
native=json.loads((out/'predictions.json').read_text())
original=json.loads((base/'predictions.json').read_text())
assert native['model_hashes']==original['model_hashes']
assert native['manifest_sha256']==hashlib.sha256((out/'boxes.json').read_bytes()).hexdigest()
observations=[]
for item,row,prior in zip(manifest,native['rows'],original['rows'],strict=True):
    assert all(item[k]==row[k]==prior[k] for k in ('case','view','tick'))
    poses=row['poses']
    points=[np.array(p['points'][10]) for p in poses if p['scores'][10]>=.2]
    orig=prior['poses']
    wrist=orig[0]['points'][10] if len(orig)==1 and orig[0]['scores'][10]>=.2 else None
    if item.get('donor_tick') is not None and poses and poses[0]['scores'][10]>=.2:
        wrist=poses[0]['points'][10]
    distance=median=None
    if wrist is not None and len(points)==len(fractions):
        np.testing.assert_allclose(points[0],wrist,atol=.01)
        distance=float(np.linalg.norm(np.asarray(points)-wrist,axis=1).max())
        median=np.median(points,axis=0).tolist()
    observations.append(dict(case=item['case'],view=item['view'],tick=item['tick'],donor_tick=item.get('donor_tick'),original=wrist,
                             maximum_shift_px=distance,median=median,
                             stable_original=wrist if distance is not None and distance<=3 else None))
(out/'observations.json').write_text(json.dumps(observations,indent=2)+'\n')
scores={}
for case in sorted({r['case'] for r in observations}):
    for method in ('original','stable_original','median'):
        points={(r['view'],r['tick']):r[method] for r in observations if r['case']==case}
        scores[case+'/'+method]=score_views(folder/case/'capture',points)
    archived=json.loads((base/'scores.json').read_text())
    for r,reference in zip(scores[case+'/original'],archived[case+'/vitpose'],strict=True):
        if not any(o['donor_tick'] is not None for o in observations if o['case']==case and o['tick']==r['tick']):
            assert r==reference
(out/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
for name,rows in scores.items():
    accepted=[r for r in rows if r['accepted']]
    print(name,len(accepted),'accepted;',sum(r['error_cm']<=5 for r in accepted),'accurate')
