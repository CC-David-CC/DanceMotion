"""Independently reconstruct the DART output and apply existing DanceCoach action screens."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from screen import HERE, evaluate
sys.path.insert(0,str(HERE.parents[2]/'motiongpt'))
from run_standing_suite import measure


def screen_bank(bank):
    manifest=json.loads((bank/'manifest.json').read_text())
    rows=[]
    for meta in sorted(bank.glob('*/*/generation.json')):
        src=meta.parent
        info=json.loads(meta.read_text())
        name=info['action']
        file=src/'motion.npz'
        assert sha256(file.read_bytes()).hexdigest()==info['sha256']
        with np.load(file) as f:
            pose=f['positions_y_up']
            native=f['native_features'][...,144:210].reshape(38,8,22,3)
            axes=f['world_axes']
            origin=f['world_origins']
            np.testing.assert_allclose(axes.transpose(0,2,1)@axes,np.broadcast_to(np.eye(3),axes.shape),atol=1e-5)
            assert np.min(np.linalg.det(axes))>.99999
            # Recover every block frame directly from preceding blocks in float64.
            rot=axes[0].astype(float)
            offset=origin[0].astype(float)
            world=[]
            for points in native.astype(float):
                world.append(points@rot.T+offset)
                hips=points[-2,2]-points[-2,1]
                hips[2]=0
                hips/=np.linalg.norm(hips)
                up=np.array([0.,0.,1.])
                offset=offset+rot@points[-2,0]
                rot=rot@np.stack([hips,np.cross(up,hips),up],axis=1)
            xyz=np.concatenate(world)[:,:,[0,2,1]]*[1,1,-1]
            error=np.linalg.norm(xyz-pose[2:],axis=2)
            assert pose.shape==(306,22,3) and info['fps']==30 and error.max()<1e-5
        if name.endswith('-stance'):
            test=evaluate(src,name.split('-')[0])
            passed=test['passes_both']
        else:
            test=measure(name,pose)
            passed=test['action_pass'] and test['in_place']
        rows.append(dict(source=str(src.relative_to(HERE)),action=name,index=info['batch_index'],
                         pose_sha256=sha256(pose.tobytes()).hexdigest(),reconstruction_max_m=float(error.max()),
                         source_pass=passed,screen=test))
    unique=len({r['pose_sha256'] for r in rows})
    assert len(rows)==unique==manifest['samples_per_prompt']*len(manifest['actions'])
    counts={a:sum(r['source_pass'] for r in rows if r['action']==a) for a in manifest['actions']}
    result=dict(bank=bank.name,distinct=unique,counts=counts,rows=rows)
    (bank/'action-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    screen_bank(parser.parse_args().bank.resolve())
