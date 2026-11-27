from pathlib import Path
import json,shutil
import numpy as np
here=Path(__file__).resolve().parent
scene=here.parent/'placement'
out=here.parents[4]/'site/7/identify'
out.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text())
views=['front','orbit']
shots=read(scene/'wave/scene.json')['shots']
extr=[np.array(next(s['world_to_camera_cv'] for s in shots if s['view']==v)) for v in views]
rel=extr[1]@np.linalg.inv(extr[0])
cal=dict(k=[next(s['K'] for s in shots if s['view']==v) for v in views],r=rel[:3,:3].tolist(),
    t=(rel[:3,3]*1000).tolist(),d=[[0]*5,[0]*5],sizes=[[640,480],[640,480]])
for t in (16,34):
    for v in views:shutil.copyfile(scene/'wave'/v/f'{t:04d}.png',out/f'{v}-{t}.png')
pred=read(scene/'carry/predictions.json')
poses={r['view']:r['poses'] for r in pred['rows'] if r['case']=='wave' and r['tick']==34}
stereo=next(r['stereo'] for r in read(scene/'frozen.json') if r['case']=='wave' and r['tick']==34)
candidates=[]
for r in stereo:
    if r['accepted']:
        candidates.append([(np.mean([poses[v][i]['points'][k] for k in (11,12)],axis=0)/[640,480]).tolist() for v,i in zip(views,r['pair'])])
arm_samples={}
for row in pred['rows']:
    if row['case']!='wave' or row['tick'] not in (16,34):continue
    samples=[]
    for person in row['poses']:
        center=np.mean([person['points'][i] for i in (11,12)],axis=0)
        arms={}
        for side,indices in [('left',(5,7,9)),('right',(6,8,10))]:
            points=np.array([person['points'][i] for i in indices])
            if min(person['scores'][i] for i in (*indices,11,12))<.2:continue
            if not ((points>=0)&(points<[640,480])).all():continue
            lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
            if min(lengths)<2:continue
            arms[side]=dict(shoulder_elbow_wrist_px=points.tolist(),
                wrist_above_shoulder_arm_lengths=round(float((points[0,1]-points[2,1])/sum(lengths)),3))
        samples.append(dict(pelvis_px=center.tolist(),arms=arms))
    arm_samples.setdefault(str(row['tick']),{})[row['view']]=samples
(out/'fixture.json').write_text(json.dumps(dict(cal=cal,candidates=candidates,arm_samples=arm_samples,
    pose_model='ViTPose Base Simple',model_sha256=pred['model_hashes']['model.safetensors'])))
