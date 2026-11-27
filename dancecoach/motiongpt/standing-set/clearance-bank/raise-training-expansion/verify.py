"""Audit the captured RGBs and world-to-image wrist labels for every training clip."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
images = json.loads((here/'images.json').read_text())
assert images
summary = []
for clip in sorted({r['clip'] for r in images.values()}):
    folder = here/clip/'capture'
    scene = json.loads((folder/'scene.json').read_text())
    shots = {(s['view'],s['tick']):s for s in scene['shots']}
    group = [r for r in images.values() if r['clip']==clip]
    assert len(group)==len(shots)==len({(r['view'],r['tick']) for r in group})
    source_ticks = sorted({r['source_tick'] for r in group})
    assert len(group)==2*len(source_ticks) and (np.diff(source_ticks)==4).all()
    digest = hashlib.sha256()
    with np.load(folder/'mesh.npz') as mesh:
        xyz = mesh['xyz'][:,0]
    max_error = 0.
    for view in ('front','orbit'):
        targets = np.load(folder/(view+'-targets.npy'))[:,0]
        for tick, source_tick in enumerate(source_ticks):
            shot = shots[view,tick]
            assert source_tick==shot['source_tick']
            matrix = np.array(shot['K']) @ np.array(shot['world_to_camera_cv'])[:3]
            projected = xyz[tick] @ matrix[:,:3].T + matrix[:,3]
            assert (projected[:,2]>0).all()
            error = abs(targets[tick] - projected[:,:2]/projected[:,2:]).max()
            assert error < 1e-4
            max_error = max(error,max_error)
            path = folder/view/f'{tick:04d}.png'
            with Image.open(path) as image:
                image.load()
                assert image.size==(640,480)
            digest.update(path.read_bytes())
    source = scene['source']
    side = source.get('side') or source['realized']['sides'][0]
    side_index = int(side=='right')
    wrist_height = xyz[:,20+side_index,2] - xyz[:,16+side_index,2]
    high = wrist_height>0
    transitions = np.diff(np.r_[False, high, False].astype(int))
    intervals = [[source_ticks[a], source_ticks[b-1]] for a,b in
                 zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1))]
    summary.append(dict(clip=clip, side=side, high_intervals_inclusive_source_ticks=intervals, source_ticks=len(source_ticks), images=len(group),
                        above_shoulder_wrist_instants=int((xyz[:,20:22,2]>xyz[:,16:18,2]).sum()),
                        image_stream_sha256=digest.hexdigest(), max_projection_error_px=max_error))
(here/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
