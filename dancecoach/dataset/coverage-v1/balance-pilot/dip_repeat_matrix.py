"""Index the measured results for one controller comparison without admitting a failed clip."""
import argparse
from pathlib import Path
import json

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest


def matrix(bank,files):
    rows=[]
    for filename in files:
        seen=set()
        for record in read(filename):
            if not record.get('fit_generated',True):
                continue
            n=record.get('native')
            if n is None:
                raise ValueError(f'Expected a completed physical replay in {filename}')
            trial=HERE/n['trial']
            source=HERE/n['source']
            assert source.parents[1]==bank and source.name==trial.parent.name and n['build']==trial.parents[1].name
            assert digest(source/'motion.npz')==n['original_sha256'] and digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
            assert digest(trial/'plan.npz')==n['plan_sha256']
            key=(n['build'],source.name)
            if key in seen:
                raise ValueError(f'Duplicate source and rig in {filename}')
            seen.add(key)
            physical=n['action_pass'] and n['first_pose_violation'] is None and n['max_floor_indentation_mm']<=1 and n['max_body_overlap_mm']<=1
            assert n['original_pass']==(physical and n['max_source_error_cm']<1)
            rows.append(dict(clip=source.name,build=n['build'],controller=trial.name,trial=n['trial'],
                             source_sha256=n['original_sha256'],native_sha256=n['native_trajectory_sha256'],
                             physics_ok=physical,action_ok=n['action_pass'],prepared_ok=n['prepared_pass'],source_ok=n['original_pass'],
                             peak_source_mm=10*n['max_source_error_cm'],peak_plan_mm=10*n['max_plan_error_cm'],
                             final_source_mm=10*n['final_source_error_cm'],shoe_indentation_mm=n['max_floor_indentation_mm'],
                             upright_hold_s=n['upright_clear_hold_s'][1]-n['upright_clear_hold_s'][0]))
    complete=[]
    for clip,controller in sorted(set((r['clip'],r['controller']) for r in rows)):
        group=[r for r in rows if (r['clip'],r['controller'])==(clip,controller)]
        if {r['build'] for r in group}=={'mri-small','mri-baseline','mri-large'} and all(r['source_ok'] for r in group):
            complete.append(dict(clip=clip,controller=controller))
    result=dict(fully_qualified=complete,rows=rows,inputs={f.name:digest(f) for f in files})
    (bank/'physics/controller-matrix.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Qualified',complete)
    for r in rows:
        print(r['controller'],r['clip'],r['build'],round(r['peak_source_mm'],2),r['physics_ok'],r['source_ok'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    a=p.parse_args()
    matrix(a.bank.resolve(),a.files)
