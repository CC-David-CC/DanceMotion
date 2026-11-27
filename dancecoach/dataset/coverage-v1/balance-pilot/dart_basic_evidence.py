"""Summarize prompted source banks, native whole-body trials and verified multi-room captures."""
from hashlib import sha256
import json
from pathlib import Path

from dart_physics import HERE
from dart_prompt_check import source_instructions,inspect_trial

METHOD='double-support-whole-body-arm-detail-smooth1-arm-start0.65-native-pressure'


def main():
    cases=[]
    for bank in [HERE/'dart-typed-leg-63',HERE/'dart-typed-leg-64',*sorted(HERE.glob('dart-basic-65-*/'))]:
        manifest=json.loads((bank/'manifest.json').read_text())
        action,=manifest['actions']
        screen=json.loads((bank/'action-check.json').read_text())
        decoder=json.loads((bank/'decoder-replay.json').read_text())
        assert decoder['blocks']==38*len(screen['rows'])
        parent=HERE/manifest['arm_guide']
        assert sha256(parent.read_bytes()).hexdigest()==manifest['arm_guide_sha256']
        results=json.loads((bank/(METHOD+'.json')).read_text())
        siblings=bank/'sibling-physics.json'
        if siblings.exists():
            results.extend(json.loads(siblings.read_text()))
        source_checks=[source_instructions(r,action) for r in screen['rows']]
        allowed_sources={r['source'] for r in source_checks if r['instruction_screen_pass']}
        trials=[inspect_trial(r,action) for r in results]
        for r in trials:
            if r['source'] not in allowed_sources:
                r['double_support_admission']=False
        cases.append(dict(bank=bank.name,action=action,source_pass=screen['counts'][action],
                          sources=len(screen['rows']),source_instruction_checks=source_checks,guide=str(parent.relative_to(HERE)),guide_sha256=manifest['arm_guide_sha256'],
                          guide_family_sha256=manifest.get('guide_family_sha256') or manifest['arm_guide_sha256'],
                          trials=trials))
    captures=[]
    for file in sorted(HERE.glob('*/capture-eight-*/inventory.json')):
        record=json.loads(file.read_text())
        assert sha256((file.parent/'training.npz').read_bytes()).hexdigest()==record['pack_sha256']
        row=next(r for case in cases for r in case['trials'] if r.get('trial')==record['controller_trial'])
        assert row['double_support_admission'] and record['source_sha256']==row['source_sha256']
        captures.append(dict(inventory=str(file.relative_to(HERE)),**record))
    builds=('mri-small','mri-baseline','mri-large')
    matrix={}
    for action in ('stand','raise-left','raise-right','open-arms','right-wave'):
        banks=[c for c in cases if c['action']==action]
        trials=[r for c in banks for r in c['trials']]
        passed={b:{r['source'] for r in trials if r['build']==b and r.get('double_support_admission')} for b in builds}
        source_names={r['source'] for r in trials}
        captured=[c for c in captures if c['source'] in source_names]
        matrix[action]=dict(generated=sum(c['sources'] for c in banks),
                            source_instruction_pass=sum(r['instruction_screen_pass'] for c in banks for r in c['source_instruction_checks']),
                            physically_tested_sources=len(source_names),admitted_by_rig={b:len(passed[b]) for b in builds},
                            all_rigs=len(set.intersection(*passed.values())),capture_trials=len({c['controller_trial'] for c in captured}),
                            capture_layouts=len(captured),captured_sources=len({c['source_sha256'] for c in captured}),
                            captured_guide_families=len({c['split_group'] for c in captured}),
                            full_resolution_images=sum(c['images'] for c in captured))
    largest=max((r['peak_error_cm'] for c in cases for r in c['trials'] if r.get('double_support_admission')),default=None)
    refined=[]
    for file in sorted([*HERE.glob('*/refined-captures/*/inventory.json'),*HERE.glob('*/rig-skin-captures/*/inventory.json')]):
        record=json.loads(file.read_text())
        native=HERE/record['controller_trial']
        original=native.parents[2]
        row=next(r for case in cases for r in case['trials'] if r.get('trial')==str(original.relative_to(HERE)))
        audit=json.loads((native.parent.with_suffix('.json')).read_text())['native_motion_check']
        assert audit['double_support_admission'] and row['source_sha256']==record['source_sha256']==audit['source_sha256']
        assert record['rig_sha256']==audit['rig_sha256']
        assert sha256((file.parent/'training.npz').read_bytes()).hexdigest()==record['pack_sha256']
        entry=dict(inventory=str(file.relative_to(HERE)),original_trial=row['trial'],build=row['build'],
                   timestep_ms=1000*audit['native_duration_s']/audit['steps'],**record)
        check=json.loads((file.parent/'motion-check.json').read_text())
        entry['head_surface']=check.get('head_surface')
        intervals=file.parent/'camera-intervals.npz'
        if intervals.exists():
            original_intervals=native.parent.with_name(native.parent.name+'-camera-intervals.npz')
            checksum=sha256(intervals.read_bytes()).hexdigest()
            assert checksum==sha256(original_intervals.read_bytes()).hexdigest()
            entry['physics_intervals']=dict(file=intervals.name,sha256=checksum)
        surfaces=file.parent/'wrist-surfaces.json'
        if surfaces.exists():
            labels=json.loads(surfaces.read_text())
            for room,summary in labels['rooms'].items():
                assert summary['archive_sha256']==sha256((file.parent/room/'wrist-surfaces.npz').read_bytes()).hexdigest()
            entry['wrist_surfaces']=surfaces.name
        refined.append(entry)
    (HERE/'dart-basic-evidence.json').write_text(json.dumps(dict(
        controller=METHOD,selection='First passing source per bank, plus every passing sibling in banks with sibling-physics.json. Identical planner settings across rigs.',
        physical_evaluation='All 20 landmarks on every 1 ms state, original rig-registered reference, actual contact loads and geometric admission.',
        action_matrix=matrix,largest_admitted_peak_cm=largest,cases=cases,captures=captures,refined_captures=refined),indent=2)+'\n')


if __name__=='__main__':
    main()
