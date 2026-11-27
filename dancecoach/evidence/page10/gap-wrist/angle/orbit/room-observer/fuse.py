"""Recover both wrists using RGB predictions and supplied camera calibration."""
import json
import sys
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
ensemble=here.parents[5]/'motiongpt/ensemble-pilot'
sys.path[:0]=[str(ensemble/'pair-confidence'),str(ensemble)]
from observe import geometry

for take in ('right912small','wave914small'):
    rig=json.loads((here.parent/take/'cameras.json').read_text())
    matrices=[]
    for view in ('front','oblique'):
        cam=rig['views'][view]
        m=np.array(cam['projection'])@np.asarray(cam['world_to_camera'])
        matrices.append(np.stack([(m[...,0,:]+m[...,3,:])*160,(m[...,3,:]-m[...,1,:])*160,m[...,3,:]],axis=-2))
    for condition in ('green','room'):
        records=json.loads((here/take/f'{condition}.json').read_text())
        ticks=np.arange(0,len(rig['time_s']),10)
        lite=np.full((2,len(ticks),2,2),np.nan)
        for r in records:
            e=r['estimate']
            if e['detected_up_to_two']!=1:continue
            for j,key in enumerate(('left_wrist','right_wrist')):
                if key in e['points']:
                    lite[['front','oblique'].index(r['view']),r['tick']//10,j]=np.asarray(e['points'][key])*320
        methods={'lite':lite}
        for style in ('background','textures'):
            pair=[np.load(here/style/name/f'pred-{take}-{condition}.npz')['xy'][:,:,4:6,:] for name in ('mixed','mirrored')]
            agree=(np.linalg.norm(pair[0]-pair[1],axis=-1)<=4).all(axis=0)
            methods[style]=np.where(agree[None,:,:,None],np.mean(pair,axis=0),np.nan)
        for name,pixels in methods.items():
            world=np.full((len(ticks),2,3),np.nan)
            strict=world.copy()
            for i,t in enumerate(ticks):
                for j in range(2):
                    p=pixels[:,i,j]
                    if not np.isfinite(p).all():continue
                    g=geometry([matrices[0],matrices[1][t]],p.astype(float),2)
                    if g is None:continue
                    xyz,residual,sd=g
                    world[i,j]=xyz
                    if residual<=1 and sd is not None and sd<=.05:strict[i,j]=xyz
            np.savez_compressed(here/take/f'frozen-{condition}-{name}.npz',pixels=pixels,raw=world,strict=strict,ticks=ticks)
