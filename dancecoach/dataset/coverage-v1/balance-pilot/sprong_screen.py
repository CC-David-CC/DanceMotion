"""Check complete, untrimmed SprongMotion exports with DanceCoach's existing action criteria."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from omni_alignment import HERE
from run_standing_suite import measure

JOINTS = ('pelvis l_hip r_hip spine1 l_knee r_knee spine2 l_ankle r_ankle spine3 '
          'l_foot r_foot neck l_collar r_collar head l_shoulder r_shoulder '
          'l_elbow r_elbow l_wrist r_wrist').split()


def check(folder, action, prompt):
    rows = []
    for file in sorted(folder.glob('*.f32')):
        if file.with_suffix('.joints').read_text().splitlines() != JOINTS:
            raise ValueError(f'Unexpected skeleton in {file}')
        pose = np.fromfile(file,dtype='<f4').reshape(200,22,3).astype(float)
        if not np.isfinite(pose).all():
            raise ValueError(f'Invalid values in {file}')
        metrics = measure(action,pose)
        rows.append(dict(seed=int(file.stem),file=file.name,sha256=sha256(file.read_bytes()).hexdigest(),
                         bvh_sha256=sha256(file.with_suffix('.bvh').read_bytes()).hexdigest(),**metrics,
                         source_pass=metrics['action_pass'] and metrics['in_place']))
        if rows[-1]['source_pass']:
            source = folder/action/file.stem
            source.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(source/'motion.npz',positions_y_up=pose)
            meta = dict(prompt=prompt,action=action,seed=int(file.stem),fps=20,frames=len(pose),
                        raw_source=file.name,raw_sha256=rows[-1]['sha256'],
                        sha256=sha256((source/'motion.npz').read_bytes()).hexdigest())
            (source/'generation.json').write_text(json.dumps(meta,indent=2)+'\n')
    if not rows:
        raise ValueError(f'Empty bank {folder}')
    record = dict(prompt=prompt,action=action,frames=200,fps=20,joints=JOINTS,
                  model_revision='f1c84bf0819fc408fd27187c3ecfd323e3e9412c',
                  runtime_commit='e11fe9ae04cefdf964345670eea0427e4d0049a3',
                  checkpoint_sha256='68fbd311a0d7d75f60508b35254171583c85880e7e124140457b57ac84c5de9d',
                  proposals=len(rows),source_pass=sum(r['source_pass'] for r in rows),rows=rows)
    (folder/'screen.json').write_text(json.dumps(record,indent=2)+'\n')
    inputs = [dict(action=action,index=row['seed'],source=str((folder/action/str(row['seed'])).resolve().relative_to(HERE)),
                   source_pass=True) for row in rows if row['source_pass']]
    (folder/'action-check.json').write_text(json.dumps(dict(rows=inputs),indent=2)+'\n')
    print(action,record['source_pass'],len(rows))


if __name__ == '__main__':
    check(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
