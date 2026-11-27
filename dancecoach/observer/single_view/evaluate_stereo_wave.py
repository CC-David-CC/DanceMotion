"""Evaluate the frozen stereo patch selector on disjoint right-wave trajectories."""
import hashlib
import json
import sys

import numpy as np

from benchmark import folder, standing, source_id
from refine_wrist_pixels import frames, refine, views
from select_stereo_wrist import select_wrist
sys.path.insert(0,str(standing.parent))
from run_standing_suite import wave_counts


def excursions(xyz, window):
    lateral=xyz[0,1]-xyz[0,0]
    lateral[1]=0
    lateral/=np.linalg.norm(lateral)
    arm=xyz[:,3]-xyz[:,1]
    smooth=np.array([arm[max(0,t-window+1):t+1].mean(0) for t in range(len(arm))])
    return wave_counts(smooth@lateral,smooth[:,1]>0)


def main():
    train=set(json.loads((folder/'expanded-async-fusion-results.json').read_text())['train_source_hashes'])
    banks=[]
    hashes={}
    for name in ('wrist-context','wrist-patch'):
        path=folder/f'{name}-templates.npz'
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as bank:
            banks.append(dict(bank))
    rows={}
    for seed in (261125420,261125451):
        trial=standing/f'candidates/right-wave-{seed}/standing-controller-50hz-d450'
        digest=source_id(trial.parent)
        assert digest not in train
        cameras=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
        with np.load(trial/'eight-sources-wave-evaluation.npz') as data:
            global_pixels=np.stack([data[v] for v in views])
            global_xyz=data['xyz_blender_m'][:,:,[0,2,1]].copy()
            global_xyz[:,:,2]*=-1
        pixels=[global_pixels,global_pixels.copy(),global_pixels.copy()]
        n=0
        for t,image in enumerate(frames(trial)):
            for v in range(2):
                for idx,(bank,prior) in enumerate(zip(banks,(.4,.04)),1):
                    pixels[idx][v,t,3]=refine(image[:,320*v:320*(v+1)],global_pixels[v,t,3],bank[f'v{v}_w1'],prior)
            n+=1
        assert n==len(global_xyz)
        wrist,choice=select_wrist(pixels,np.broadcast_to(np.arange(n),(2,n)),3,cameras)
        refined=global_xyz.copy()
        refined[:,3]=wrist
        with np.load(trial/'motion.npz') as data:
            truth=data['positions_y_up'][:,[16,17,20,21]]
            times=data['time_s']
        row=dict(source_hash=digest,frames=n)
        for name,xyz in [('reference',truth),('global',global_xyz),('refined',refined)]:
            err=np.linalg.norm(xyz[:,3]-truth[:,3],axis=1)
            row[name]=dict(wrist_mean_m=float(err.mean()),wrist_p95_m=float(np.percentile(err,95)),
                           half_excursions=excursions(xyz,1),causal_five_sample_half_excursions=excursions(xyz,5))
        rows[seed]=row
        np.savez_compressed(trial/'stereo-patch-wave.npz',refined_y_up_m=refined,pixel_candidates=pixels,
                            choice=choice,time_s=times)
    (folder/'stereo-wave-transfer.json').write_text(json.dumps(dict(template_sha256=hashes,results=rows),indent=2)+'\n')


if __name__=='__main__':
    main()
