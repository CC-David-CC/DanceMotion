import hashlib,json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root.parent))
from cesium_skin import skin,faces
src=root/'transfer-scenes/physical-six'
sources=json.loads((src/'scene.json').read_text())
with np.load(src/'world-motion.npz') as f:
    positions=f['positions_y_up'][:101]
original=json.loads((here.parent/'multijoint/orbit/scene.json').read_text())
old={t['native_positions_sha256'] for t in original['tracks']}
cal=[]
for case,indices in [('wave',[1,4]),('stand',[2,5])]:
    out=here/case
    out.mkdir(exist_ok=True)
    cfg=original.copy()
    cfg['tracks']=[]
    pos=positions[:,indices].copy()
    for i,idx in enumerate(indices):
        track=sources['tracks'][idx].copy()
        assert track['native_positions_sha256'] not in old
        shift=np.array([(-.68,.68)[i],0,0])-pos[0,i,0]*[1,0,1]
        pos[:,i]+=shift
        track['translation_m']=(np.array(track['translation_m'])+shift).tolist()
        cfg['tracks'].append(track)
    xyz=pos[..., [0,2,1]]*[1,-1,1]
    cfg['source_sha256']=hashlib.sha256(np.ascontiguousarray(xyz).tobytes()).hexdigest()
    vertices=np.array([[skin(p,1.) for p in frame] for frame in xyz],dtype=np.float32)
    np.savez_compressed(out/'mesh.npz',vertices=vertices,faces=faces,xyz=xyz)
    cams={}
    for s in cfg['shots']:
        cams[s['view'],s['tick']]=np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3]
    for v in ['front','orbit']:
        uv=[]
        for t,poses in enumerate(xyz):
            cam=cams[v,t]
            q=poses@cam[:,:3].T+cam[:,3]
            uv.append(q[:,:,:2]/q[:,:,2:])
        np.save(out/(v+'-targets.npy'),uv)
    (out/'scene.json').write_text(json.dumps(cfg))
    cal.extend(dict(case=case,tick=t,cameras=[cams[v,t].tolist() for v in ('front','orbit')]) for t in range(101))
(here/'calibration.json').write_text(json.dumps(cal))
