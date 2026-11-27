"""Prepare a full-rate Blender performance using a fresh native MuJoCo admission."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile

import mujoco
import numpy as np

from dart_physics import HERE, audit
from dart_prompt_check import inspect_trial,source_instructions
from world_reference import BODIES, SLOTS
sys.path.insert(0, str(HERE.parents[1]))
from prompt_studio import RigSkin, SkinGirth, faces, skin


def prepare(trial, destination):
    report = json.loads((trial / 'report.json').read_text())
    source, rig = Path(report['source']), Path(report['rig'])
    source_meta = json.loads((source/'generation.json').read_text())
    bank = source.parents[1]
    if source_meta.get('model')=='CLoSD DiP':
        from verify_support_transfer import audit as audit_balance
        from omni_replay_guides import digest
        native=audit_balance(trial)
        action='balance-'+source.parent.name
        manifest=bank/'request.json'
        request=json.loads(manifest.read_text())
        if request['prompt']!=source_meta['prompt'] or not native['original_pass']:
            raise ValueError(f'Unqualified generated balance {trial}')
        screen=json.loads((bank/'screen.json').read_text())
        source_row,=(r for r in screen['rows'] if HERE/r['path']==source)
        replay=json.loads((bank/'model-replay.json').read_text())
        reproduced,=(r for r in replay['rows'] if bank/r['clip']==source)
        assert source_row['passes_both'] and reproduced['sha256']==native['original_sha256']
        assert replay['checkpoint_sha256']==source_meta['checkpoint_sha256']
        stance=source.parent.name.split('-')[0]
        direction_check = {}
        if request.get('weight_shift') and request.get('family_reference_sha256'):
            from dip_direction_physics import measure_direction
            from dip_direction_screen import source_direction

            experiment = bank.parents[1]
            protocol = json.loads((experiment/'protocol.json').read_text())
            direction, = [name for name, prompt in protocol['prompts'].items() if prompt == request['prompt']]
            assert stance == protocol['support']
            assert digest(experiment/(direction+'-paths.npz')) == request['guide_sha256']
            guide, = [path for path in experiment.glob('*/*/physics/contact-feedback-*/goals.npz')
                      if digest(path) == request['family_reference_sha256']]
            lineage = json.loads((guide.parent/'lineage.json').read_text())
            assert lineage['goals_sha256'] == digest(guide)
            parent = HERE/lineage['source']
            assert digest(parent/'motion.npz') == lineage['source_sha256']
            assert digest(parent.parents[1]/'model-replay.json') == request['parent_replay_sha256']
            with np.load(source/'motion.npz') as raw:
                _, duration, span = source_direction(raw['positions_y_up'], source_meta['fps'], direction, source_row, protocol)
            assert duration + 1e-10 >= protocol['min_direction_hold_seconds']
            measured = dict(native=native)
            measure_direction(measured, direction, rig, protocol)
            assert measured['admitted']
            split_group = digest(experiment.parent/'protocol.json')
            direction_check = dict(direction=direction, source_interval_s=span, physical_interval_s=measured['direction_interval_s'],
                                   feedback_lineage_sha256=digest(guide.parent/'lineage.json'), protocol_sha256=digest(experiment/'protocol.json'))
        else:
            if stance=='right':
                candidates=HERE.glob('right-transfer-*/right-rig.npz')
            elif stance=='left':
                candidates=(HERE/'dip-feedback-guides').rglob('left-rig.npz')
            else:
                raise ValueError(f'Unknown balance stance {stance}')
            guide,=(f for f in candidates if digest(f)==request['rig_reference_sha256'])
            with np.load(guide) as z:
                split_group=z['parent_sha256'].item()
        with np.load(trial/'native-poses.npz') as z:
            duration=float(z['time_s'][-1])
        evidence=dict(native,qualified=True,source_sha256=native['original_sha256'],rig_sha256=native['physics_sha256'],
                      peak_error_cm=native['max_source_error_cm'],final_error_cm=native['final_source_error_cm'],
                      native_duration_s=duration,support_mode='single-leg balance')
        source_check=dict(source=source_row['path'],instruction_screen_pass=True,model_replay=reproduced,**direction_check)
        reference_name='rig-registered DiP source'
    else:
        action = source_meta['action']
        screen = json.loads((bank/'action-check.json').read_text())
        source_row, = (r for r in screen['rows'] if HERE/r['source']==source)
        source_check = source_instructions(source_row,action)
        evidence = inspect_trial(audit(source, rig, trial),action)
        if not source_check['instruction_screen_pass'] or not evidence['double_support_admission']:
            raise ValueError(f"Trial failed double-support admission {trial}")
        manifest=bank/'manifest.json'
        generation=json.loads(manifest.read_text())
        split_group=generation.get('guide_family_sha256') or generation['arm_guide_sha256']
        reference_name='rig-registered DART source'
    if sha256((source / 'motion.npz').read_bytes()).hexdigest() != evidence['source_sha256']:
        raise ValueError("Source motion hash changed")
    profile = json.loads((rig / 'report.json').read_text())
    model = mujoco.MjModel.from_xml_path(str(rig / 'actuated_model.xml'))
    rig_skin = RigSkin(model, articulated=True,fit_crown=source_meta.get('model')=='CLoSD DiP')
    girth = SkinGirth(arm=profile['arm_radius_ratio'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        out = Path(temp) / 'take'
        out.mkdir()
        with np.load(trial / 'trajectory.npz') as data:
            xyz, times = data['actual'], data['time_s']
            np.testing.assert_allclose(np.diff(times), .02, atol=1e-9)
            np.testing.assert_allclose(times[[0,-1]], [0,evidence['native_duration_s']], atol=1e-8)
            pose = np.zeros((len(times),22,3))
            pose[:, SLOTS] = xyz
            vertices=[]
            crowns=[]
            for p,q in zip(pose,data['qpos'],strict=True):
                vertices.append(skin(p,profile['body_scale'],girth=girth,rigid_vertices=rig_skin.pose(q)))
                crowns.append(rig_skin.crown_z)
            vertices=np.asarray(vertices,np.float32)
            visual_crowns=vertices[:,rig_skin.head_mask,2].max(axis=1)
            head_check=dict(method='Cesium head fitted to the physical head sphere; original mesh topology and skin weights',
                            max_crown_difference_m=float(np.max(np.abs(visual_crowns-crowns))))
            if source_meta.get('model')=='CLoSD DiP':
                head_check['upper_cranium_fit']='Fixed radial fit to the physical head sphere in the neutral bind pose'
            if head_check['max_crown_difference_m']>=.01:
                raise ValueError(f"Rendered crown misses the physical crown: {head_check}")
            if action.startswith('raise-'):
                side=action.split('-')[1]
                height=xyz[:,BODIES.index(side+'_wrist'),2]
                head_check['peak_wrist_over_visual_crown_m']=float((height-visual_crowns).max())
                head_check['peak_wrist_over_physical_crown_m']=float((height-crowns).max())
                if head_check['peak_wrist_over_visual_crown_m']<=0:
                    raise ValueError(f"Rendered raise misses the crown: {head_check}")
            np.savez_compressed(out/'geometry.npz', vertices=vertices,faces=faces,xyz=xyz,time_s=times,
                                joint_names=BODIES,visual_crown_z_m=visual_crowns,physical_crown_z_m=crowns)
        for path in [source/'motion.npz',source/'generation.json',rig/'actuated_model.xml',
                     trial/'plan.npz',trial/'native-poses.npz',trial/'trajectory.npz']:
            shutil.copy2(path,out/path.name)
        shutil.copy2(manifest,out/'generator-manifest.json')
        shutil.copy2(trial/'report.json',out/'controller-report.json')
        check = dict(controller_trial=str(trial.relative_to(HERE)),physics=evidence,source_instruction_check=source_check,
                     split_group=split_group,joint_names=BODIES,
                     admission=dict(accepted=True,target='original_registered_motion',
                                    geometry_sha256=sha256((out/'geometry.npz').read_bytes()).hexdigest()),
                     head_surface=head_check,reference=reference_name,label_source='realized MuJoCo body origins')
        (out/'motion-check.json').write_text(json.dumps(check,indent=2)+'\n')
        out.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    prepare(args.trial.resolve(),args.destination.resolve())
