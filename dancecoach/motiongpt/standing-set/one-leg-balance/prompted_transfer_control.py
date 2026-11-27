"""Compare the current support controller on original and constrained MotionGPT lift targets."""
import json
import subprocess
import sys

import numpy as np

from score import here, digest, replay

out=here/'prompted-transfer-control'
out.mkdir(exist_ok=True)
rows=[]
for case in json.loads((here/'protocol.json').read_text())['cases']:
    side=case['stance']
    stance=int(side=='right')
    free=1-stance
    original=here/f"balance-{side}-{case['seed']}"
    with np.load(original/'motion.npz') as data:
        source=data['positions_y_up'].copy()
    # Extract the strongest contiguous free-ankle excursion above its standing height.
    signal=source[:,7+free,1]-source[0,7+free,1]
    peak=int(signal.argmax())
    low=np.flatnonzero(signal[:peak]<=.1*signal[peak])
    high=np.flatnonzero(signal[peak:]<=.1*signal[peak])
    a=int(low[-1]) if len(low) else 0
    b=peak+int(high[0]) if len(high) else len(signal)-1
    excursion=np.maximum(0,signal[a:b+1]-np.linspace(signal[a],signal[b],b-a+1))
    assert excursion.max()>0
    for adapted in (False,True):
        folder=out/(side+'-constrained') if adapted else original
        if adapted:
            folder.mkdir(exist_ok=True)
            # A neutral rig supplies the remaining channels. Only the generated ankle curve is transferred.
            with np.load(here/f'load-gated-{side}/motion.npz') as archive:
                pose=archive['positions_y_up'].copy()
            t=np.arange(len(pose))/20
            x=np.linspace(1.75,5.75,len(excursion))
            requested_height=min(float(excursion.max()),.085)
            lift=np.interp(t,x,excursion/excursion.max()*requested_height,left=0,right=0)
            # Keep the authored transfer until the generated lift has returned to ground.
            for joint in (7+free,10+free):
                pose[:,joint,1]=pose[0,joint,1]+lift
            # Solve the modified swing leg to preserve segment lengths.
            h,k,f=1+free,4+free,7+free
            upper=np.linalg.norm(pose[0,k]-pose[0,h])
            lower=np.linalg.norm(pose[0,f]-pose[0,k])
            axis=pose[:,f]-pose[:,h]
            dist=np.linalg.norm(axis,axis=1,keepdims=True)
            axis/=dist
            along=(upper**2-lower**2+dist**2)/(2*dist)
            pole=pose[:,k]-pose[:,h]
            pole-=np.sum(pole*axis,axis=1,keepdims=True)*axis
            pole/=np.maximum(np.linalg.norm(pole,axis=1,keepdims=True),1e-10)
            pose[:,k]=pose[:,h]+along*axis+np.sqrt(np.maximum(0,upper**2-along**2))*pole
            np.savez_compressed(folder/'motion.npz',positions_y_up=pose)
        flags=['--standing-controller','--standing-target',str(folder/'motion.npz'),'--capture-hz','50',
               '--arm-gravity','--track-weight-shift','--lateral-damping','450','--load-gated-lift',side,
               '--center-over-shoe','--hip-transfer','--anticipate-landing','--bilateral-landing','--landing-transfer',
               '--swing-pitch','--stance-pressure','--level-shoes','--brake-transfer','--trial-rig',str(here/'flat-roll-ankles.xml')]
        with (folder/'prompted-transfer.log').open('w') as log:
            subprocess.run([sys.executable,str(here.parents[1]/'track_arms.py'),*flags],check=True,stdout=log,stderr=log)
        report,=folder.glob('*-early-bilateral-landing-swing-pitch-pressure-level-flat-roll-ankles/report.json')
        meta=json.loads(report.read_text())
        assert meta['target_sha256']==digest(folder/'motion.npz')
        rows.append(dict(stance=side,adapted=adapted,generated_sha256=digest(original/'motion.npz'),
                         controller_target_sha256=meta['target_sha256'],source_excursion_frames=[a,b],
                         source_peak_m=float(excursion.max()),gate=meta['lift_gate'],physics=replay(report.parent)))
        (out/'scores.json').write_text(json.dumps(rows,indent=2)+'\n')
