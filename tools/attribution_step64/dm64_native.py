"""Extract and measure the new saved three-person scene through inherited code."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dm64_common import *
from dm64_catalog import identity_rows


def run(root):
    package_check(HERE)
    cp, d = checkpoint(), design()
    recheck(root, cp['files'])
    modules = bind_modules(root)
    core, g, native = (modules[n] for n in ('capture_core', 'dm54_geometry', 'dm54_native'))
    measure = modules['dm59_measure']
    plan = read(root, WORK + '/plan.json')
    require(plan['design'] == d and plan['design_sha256'] == sha(HERE / 'design.json')
            and plan['checkpoint_sha256'] == cp['files'], 'Native experiment plan changed')
    source = read(root, SOURCE)
    ann = read(root, ANNOTATION)
    bundle = core.bind_inputs(root, INSPECTION, schedule_file=SCHEDULE)
    core.verify_annotations(root, ann, bundle)
    rows = identity_rows(source, ann, modules)
    frames = {r['truth']['source_frame']: r for r in rows['frames']}
    require(sorted(frames) == d['source_frames'], 'Native sample inventory changed')
    bound = {**bundle['input_sha256'], ANNOTATION: sha(safe(root, ANNOTATION)),
             WORK + '/plan.json': sha(safe(root, WORK + '/plan.json'))}
    import bpy
    require(bpy.app.version_string == '5.0.1', 'Use the accepted Blender 5.0.1')
    print('STEP64_NATIVE_CONTROLS', flush=True)
    controls = native.native_controls(bpy, core)
    modules['dm59_verify'].check_controls(controls)
    publish(root / WORK / 'native_controls.json', controls)
    print('STEP64_LOAD_NEW_VERIFIED_ANIMATION_NO_RENDER', flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(safe(root, bundle['blend_relative'])),
                             load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    inspect, capture = modules['inspection_scene'], modules['capture']
    size = ann['render_settings']['resolution']
    fixed = inspect.read_saved_inspection_metadata(scene, bundle['plan'],
            bundle['source_relative'], bundle['report']['source_sha256'], True)
    require(fixed == bundle['report']['fixed_cameras'], 'Native camera inventory changed')
    require(capture.configure_render(scene, size) == ann['render_settings'], 'Render interpretation changed')
    ids = [p['id'] for p in source['frames'][0]['people']]
    rig = modules['kinematics'].make_dancer()
    capsules = modules['surface_geometry'].body_capsules(rig)
    actors = inspect.rebind_actors(bpy, ids, capsules)
    registry = g.registry_for(ids, capsules, source['stage'])
    room = modules['stage_scene'].verify_stage_loaded(bpy, {**source, 'frames': bundle['selected']})
    # The room helper's historical no-export wording does not describe this new capture.
    room = {k: v for k, v in room.items() if k != 'limitations'}
    summary = {'schema': 'dancemotion.step64.native_measurement.v1',
               'status': 'THREE_PERSON_NATIVE_EVIDENCE_WRITTEN',
               'blender_version': bpy.app.version_string, 'registry': registry,
               'source_frames': d['source_frames'], 'samples': [], 'room': room,
               'semantics': measure.SEMANTICS,
               'input_sha256': bound, 'new_rgb_images_in_measurement_pass': 0,
               'simulation_steps': 0, 'animation_rebuilt': False, 'native_scene_saved': False,
               'learned_inference': False,
               'material_binding': 'same hash-bound saved native scene; opaque profile measured on reload; fixed capture has no separate material fingerprint'}
    material_plan = None
    started = time.monotonic()
    for number, f in enumerate(d['source_frames'], 1):
        frame = frames[f]
        original = source['frames'][f - 1]
        print(f'STEP64_EXTRACT_NATIVE_SAMPLE {number}/3 frame={f}', flush=True)
        audit = capture.audit_sample(bpy, bundle, original, actors, rig, capsules)
        before = modules['lighting_study'].nonlighting_snapshot(bpy, scene, size)
        material = native.opaque_materials(scene)
        for view in frame['views']:
            witness = view['image']['native_witness']
            require(witness['scene_snapshot_before'] == witness['scene_snapshot_after'] == before['sha256'],
                    'Fresh native mesh differs from captured RGB geometry')
            require(view['camera']['native_signature'] == before['cameras'][view['camera_id']],
                    'Fresh native camera differs from captured RGB')
        lighting = modules['stage_scene'].verify_lighting(bpy, scene, source['stage']['lighting'])
        evidence = native.collect_native(bpy, scene, size, registry)
        require(g.snapshot_from_evidence(evidence) == before, 'Copied mesh does not reproduce native snapshot')
        if material_plan is None:
            material_plan = measure.surface_plan(evidence, registry)
            require(len(material_plan['samples']) == d['expected_counts']['persistent_surface_samples'],
                    'Persistent material sample inventory changed')
            for locked in d['witnesses']:
                require(material_plan['samples'].get(locked['sample_id']) == locked['material_address'],
                        'Locked witness material address changed: ' + locked['label'])
            publish(root / WORK / 'surface_plan.json', material_plan)
        mesh_rel = f'{WORK}/meshes_{f:06d}.json.gz'
        modules['dm59_common'].save_mesh(safe(root, mesh_rel, exists=False), evidence)
        result = measure.measure_frame(frame, frame['views'], evidence, material_plan, modules, progress=True)
        evidence_rel = f'{WORK}/evidence_{f:06d}.json'
        publish(root / evidence_rel, result)
        after = modules['lighting_study'].nonlighting_snapshot(bpy, scene, size)
        require(after == before and native.opaque_materials(scene) == material,
                'Measurement changed scene geometry or materials')
        require(modules['stage_scene'].verify_lighting(bpy, scene, source['stage']['lighting']) == lighting
                and capture.observe_render_settings(scene) == ann['render_settings'],
                'Measurement changed lighting or image interpretation')
        summary['samples'].append({'source_frame': f, 'time_seconds': original['time_seconds'],
            'world_sample_id': frame['world_id'], 'mesh_file': mesh_rel, 'mesh_sha256': sha(root / mesh_rel),
            'evidence_file': evidence_rel, 'evidence_sha256': sha(root / evidence_rel),
            'snapshot_before': before, 'snapshot_after': after, 'geometry_audit': audit,
            'opaque_materials': material, 'lighting_audit': lighting})
        print(f'STEP64_NATIVE_SAMPLE_WRITTEN {number}/3 frame={f}', flush=True)
    recheck(root, bound)
    recheck(root, cp['files'])
    package_check(HERE)
    check_imported_sources(root)
    summary['elapsed_seconds'] = time.monotonic() - started
    summary['surface_plan_sha256'] = sha(root / WORK / 'surface_plan.json')
    summary['native_controls_sha256'] = sha(root / WORK / 'native_controls.json')
    publish(root / WORK / 'measurements.json', summary)
    print('THREE_PERSON_NATIVE_EVIDENCE_WRITTEN', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    project = Path(args.project).expanduser().resolve()
    try:
        run(project)
    except Exception as error:
        path = safe(project, WORK + '/native_failure.json', exists=False)
        if path.parent.is_dir() and not path.exists():
            publish(path, {'status': 'STEP64_NATIVE_FAILED', 'error': str(error),
                           'traceback': traceback.format_exc()})
        print('STEP64_NATIVE_FAILED: ' + str(error), flush=True)
        raise
