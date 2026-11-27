"""Compare matched DiP decodes and separate source fit from motor execution on selected trials."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference


def read(path):
    return json.loads(path.read_text())


def compare():
    guides=HERE/'dip-feedback-guides'
    parent=read(HERE/'solved-guides/lineage.json')['left_physics']
    xml=Path(read(HERE/parent['trial']/'report.json')['rig'])/'actuated_model.xml'
    assert digest(xml)==parent['physics_sha256']
    m=mj.MjModel.from_xml_path(str(xml))
    banks={}
    for request in sorted(HERE.glob('dip-prompt-*/request.json')):
        r=read(request)
        if r['seed']!=261140051:
            continue
        mode=('rig-peak' if r.get('rig_worst_16_weight') else 'rig' if r.get('rig_reference_sha256') else 'stance' if r.get('additional_stance_horizontal_mse_weight')
              else 'all' if r.get('guided_slots') else 'five')
        if (mode,r['steps']) in banks:
            raise ValueError("Ambiguous matched configuration")
        banks[mode,r['steps']]=request.parent
    control=banks['five',180]
    results={}
    with np.load(guides/'left-rig.npz') as guide:
        goal=guide['goal']
        neutral=guide['neutral']
        assert guide['rig_sha256'].item()==digest(xml)
        assert guide['parent_sha256'].item()==parent['native_trajectory_sha256']
        for (mode,steps),bank in sorted(banks.items()):
            request=read(bank/'request.json')
            if mode in ('rig','rig-peak'):
                assert request['rig_reference_sha256']==digest(guides/'left-rig.npz')
            decoder=read(bank/'model-replay.json')
            replay={r['clip']:r['sha256'] for r in decoder['rows']}
            screen=read(bank/'screen.json')
            scores={r['path']:r for r in screen['rows']}
            clips=[]
            for file in sorted(bank.glob('*/*/motion.npz')):
                key=file.parent.relative_to(bank)
                original=control/key
                assert replay[str(key)]==digest(file)
                a=read(original/'generation.json')
                b=read(file.with_name('generation.json'))
                shared=('prompt','seed','batch_index','batch_size','checkpoint_sha256','config_sha256','encoder_files','stats','prefix_sha256','block_prompts','cfg','fps','frames')
                assert all(a[k]==b[k] for k in shared)
                with np.load(original/'motion.npz') as old,np.load(file) as new:
                    np.testing.assert_array_equal(old['final_step_latents'][0,0],new['final_step_latents'][0,0])
                    for slot in old['guided_slots']:
                        j=old['guided_slots'].tolist().index(slot)
                        k=new['guided_slots'].tolist().index(slot)
                        np.testing.assert_array_equal(old['guided_path'][:,j],new['guided_path'][:,k])
                    _,points=reference(m,new['positions_y_up'].astype(float),b['fps'])
                    points[:,13]=calibrated_head(m,points,neutral)
                error=np.linalg.norm(points-goal,axis=-1)
                k,j=np.unravel_index(error.argmax(),error.shape)
                score=scores[str(file.parent.relative_to(HERE))]
                clips.append(dict(clip=str(key),source_sha256=replay[str(key)],rms_cm=float(100*np.sqrt((error**2).mean())),
                                  peak_cm=float(100*error[k,j]),worst_joint=BODIES[j],worst_time_s=k/b['fps'],
                                  source_pass=score['passes_both'],stance_max_travel_cm=score['absolute']['max_stance_travel_m']*100))
            physical=read(bank/'physics/verification.json')
            native={}
            for r in physical:
                n=r.get('native')
                native[r['build']]=dict(clip=r['source'],rejection=r.get('rejection'),native=n)
                if n:
                    assert n['original_sha256']==r['source_sha256']==digest(HERE/r['source']/'motion.npz')
            results[f'{mode}-{steps}']=dict(bank=bank.name,source_pass=sum(r['source_pass'] for r in clips),
                median_rms_cm=float(np.median([r['rms_cm'] for r in clips])),worst_clip_peak_cm=max(r['peak_cm'] for r in clips),
                clips=clips,physics=native)
    report=dict(guide_parent=parent['trial'],guide_rig='mri-small',parent_trajectory_sha256=parent['native_trajectory_sha256'],
        method="Decoded generator joints registered once to the small rig, then compared on the generator clock to its measured guide. Physics trials separately score generated targets on each rig at native timesteps.",
        selections="Each method uses the existing worst-rig starting-shoe screen to choose one passing source for all rigs. Selected batch indices may differ between methods.",
        actions=results)
    (HERE/'dip-full-body-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print([(k,v['source_pass'],round(v['median_rms_cm'],2)) for k,v in results.items()])


if __name__=='__main__':
    compare()
