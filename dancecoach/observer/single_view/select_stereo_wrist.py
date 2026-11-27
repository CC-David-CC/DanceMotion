"""Resolve competing image-based wrist estimates using supplied stereo camera geometry."""
import json
import numpy as np

from benchmark import folder, standing
from render_async_fusion import project
from triangulate import reconstruct


def select_wrist(pixels,ids,j,cameras):
    valid=(ids>=0).all(axis=0)
    scores,poses=[],[]
    for a in range(len(pixels)):
        for b in range(len(pixels)):
            obs={name:pixels[m][v,ids[v,valid],j] for v,(name,m) in enumerate([('front',a),('oblique',b)])}
            blender=reconstruct(obs,cameras)
            pose=blender[:,[0,2,1]].copy()
            pose[:,2]*=-1
            score=np.zeros(len(pose))
            for v,name in enumerate(('front','oblique')):
                score+=np.linalg.norm(project(pose,cameras[name])-obs[name],axis=1)
                score+=.08*np.linalg.norm(obs[name]-pixels[0][v,ids[v,valid],j],axis=1)
            scores.append(score)
            poses.append(pose)
    winner=np.argmin(scores,axis=0)
    selected=np.array(poses)[winner,np.arange(len(winner))]
    return selected,winner


def main():
    baseline=json.loads((folder/'expanded-async-fusion-results.json').read_text())
    results,outputs={},{}
    with np.load(folder/'expanded-async-fusion-evaluation.npz') as raw,np.load(folder/'wrist-context-predictions.npz') as context,np.load(folder/'wrist-patch-predictions.npz') as patch:
        for side,j in [('left',2),('right',3)]:
            skill='raise-'+side
            trial=standing/baseline['results'][skill+'_clean']['trial']
            cameras=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
            pixels=[raw[skill+'_frozen_observer_pixels'],context[skill+'_pixels'],patch[skill+'_pixels']]
            for condition in ('clean','front_delayed','oblique_delayed'):
                key=skill+'_'+condition
                ids=raw[key+'_source_frames']
                valid=(ids>=0).all(axis=0)
                selected,winner=select_wrist(pixels,ids,j,cameras)
                err=np.linalg.norm(selected-raw[skill+'_truth_y_up_m'][valid,j],axis=1)
                results[key]=dict(frames=len(err),mean_error_m=float(err.mean()),p95_m=float(np.percentile(err,95)))
                outputs[key+'_pose_y_up_m']=selected
                outputs[key+'_choice']=winner
                outputs[key+'_frames']=np.flatnonzero(valid)
    np.savez_compressed(folder/'stereo-wrist-selection.npz',**outputs)
    (folder/'stereo-wrist-selection.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
