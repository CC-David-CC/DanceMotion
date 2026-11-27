"""Count continuous wrist excursions from stereo heatmaps and camera matrices."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from run_standing_suite import wave_crossings
bundle = here.parents[2]/'evidence/page10/gap-wrist/angle/orbit/wrist-heatmap/mixed/agreement/bundle'
sys.path.insert(0,str(bundle))
from pair_views import intersect


def count(xyz):
    # Left/right shoulders define a horizontal lateral axis for this stationary dancer.
    shoulders = xyz[:,1]-xyz[:,0]
    shoulders[:,2] = 0
    finite = np.isfinite(shoulders).all(axis=1)
    valid = np.isfinite(xyz[:,[1,2,3]]).all(axis=(1,2))
    if not finite.any():
        return dict(valid_frames=0,crossings=[],repetitions=[],status='no shoulder axis')
    axis = np.median(shoulders[finite],axis=0)
    axis /= np.linalg.norm(axis)
    raised = valid & (xyz[:,3,2]>xyz[:,2,2])
    groups = wave_crossings((xyz[:,3]-xyz[:,1])@axis,raised)
    crossings, events = [], []
    for start,ticks in groups:
        crossings.extend(ticks)
        for i in range(0,len(ticks)-1,2):
            events.append(dict(start_s=start/50, end_s=(ticks[i+1]+1)/50,
                               crossing_s=[t/50 for t in ticks[i:i+2]]))
            start=ticks[i+1]+1
    return dict(valid_frames=int(valid.sum()),raised_frames=int(raised.sum()),
                crossings=[t/50 for t in crossings],repetitions=events,
                status='continuous spans only')


def main():
    camfile = here/'composed-half-speed/camera-matrices.json'
    cams = json.loads(camfile.read_text())
    result = dict(calibration_sha256=hashlib.sha256(camfile.read_bytes()).hexdigest(),
                  fps=50,agreement_px=4,excursion_m=.08,conditions={})
    for scene in ('mesh-black','mesh-gray'):
        path = here/'arm-heatmap-transfer'/scene/'background-weights'
        for pair in ('original','varied'):
            visibility, pixels, matrices, hashes = [], [], [], {}
            for view,cam in cams.items():
                m = np.asarray(cam['projection']) @ np.asarray(cam['world_to_camera'])
                matrices.append(np.stack([(m[0]+m[3])*160,(m[3]-m[1])*160,m[3]]))
                file = path/f'pred-wave-{view}.npz'
                hashes[view] = hashlib.sha256(file.read_bytes()).hexdigest()
                with np.load(file) as a:
                    first,second = [a[key][:,[0,1,3,5]] for key in (pair,pair+'_mirror')]
                visibility.append(np.linalg.norm(first-second,axis=2)<=4)
                pixels.append((first+second)/2)
            mask = np.logical_and.reduce(visibility)
            xyz = np.full((*mask.shape,3),np.nan)
            for t,j in zip(*np.nonzero(mask)):
                point = intersect(matrices,[p[t,j] for p in pixels])
                if point is not None:
                    xyz[t,j] = point
            np.savez_compressed(path/f'{pair}-arm-observations.npz',xyz=xyz)
            result['conditions'][f'{scene}-{pair}'] = dict(input_sha256=hashes,**count(xyz))
    (here/'arm-heatmap-transfer/observed-wave-counts.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
