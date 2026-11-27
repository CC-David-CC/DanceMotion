#!/usr/bin/env python3
"""Generate a small native-SOMA motion-reference and multicamera dataset."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
from dm_common import config_hash, expected_counts, json_read, json_write, prepare_scenes, sha256

HERE = Path(__file__).resolve().parent


def code_identity():
    return {p.name: sha256(p) for p in sorted(HERE.glob('*.py'))}


def verify_camera_records(folder, scene, positions, time, report):
    """Match each saved image and annotation to its calibrated world-space sample."""
    renders = folder / 'renders'
    indices = scene['capture_indices']
    camera_ids = [cam['id'] for cam in [*scene['cameras']['fixed'],scene['cameras']['moving']]]
    cameras = json_read(renders / 'cameras.json')['cameras']
    if set(cameras) != set(camera_ids):
        raise ValueError('Calibration and scene camera IDs differ')
    expected = {(cid,i) for cid in camera_ids for i in indices}
    images = {(row['camera_id'],row['motion_frame_index']):row for row in report['images']}
    if set(images)!=expected or len(images)!=len(report['images']):
        raise ValueError('Incomplete or duplicate camera images')
    max_error = 0.
    for cid in camera_ids:
        records=cameras[cid]
        if [r['motion_frame_index'] for r in records]!=indices:
            raise ValueError('Calibration frame indices differ')
        with np.load(renders / f'annotations_{cid}.npz',allow_pickle=False) as a:
            np.testing.assert_array_equal(a['motion_frame_indices'],indices)
            np.testing.assert_array_equal(a['timestamps_s'],time[indices])
            xyz=positions[indices]
            np.testing.assert_allclose(a['joint_positions_world'],xyz,atol=2e-5,rtol=0)
            for n,(i,r) in enumerate(zip(indices,records)):
                image=images[cid,i]
                path=f'rgb/{cid}/{i:06d}.png'
                if (image['path']!=path or sha256(renders/path)!=image['sha256'] or
                        image['timestamp_s']!=time[i] or r['timestamp_s']!=time[i]):
                    raise ValueError('Image identity or timestamp mismatch: '+path)
                w2c=np.asarray(r['world_to_camera_cv'])
                cam=xyz[n] @ w2c[:3,:3].T+w2c[:3,3]
                uvw=cam @ np.asarray(r['K']).T
                uv=uvw[...,:2]/uvw[...,2:]
                diff=np.linalg.norm(uv-a['uv_px'][n],axis=-1)
                if not np.isfinite(diff).all() or diff.max()>0.001:
                    raise ValueError('Saved image projections disagree with world motion: '+path)
                max_error=max(max_error,float(diff.max()))
                np.testing.assert_allclose(cam[...,2],a['depth_m'][n],atol=2e-5,rtol=1e-6)
            owners=a['first_surface_owner']
            classes=a['first_surface_class']
            if owners.shape!=xyz.shape[:-1] or classes.shape!=owners.shape or not np.all(
                    (owners>=-3)&(owners<=scene['dancer_count'])):
                raise ValueError('Invalid first-surface ownership array')
            person=np.arange(1,scene['dancer_count']+1)[None,:,None]
            inferred=np.select([owners==-2,owners==0,owners==person,owners>0,owners==-1],[0,1,2,3,4],default=5)
            np.testing.assert_array_equal(classes,inferred)
    return dict(image_frame_pairs=len(expected),max_world_reprojection_error_px=max_error)


def verify_outputs(out, scene_index, config):
    expected = expected_counts(config)
    image_count = 0
    projection_count = 0
    per_scene = []
    camera_by_group = {}
    shared_people = {}
    for item in scene_index['scenes']:
        folder = out / item['path']
        scene = json_read(folder / 'scene.json')
        skel = json_read(folder / 'skeleton.json')
        if len(skel['names']) != 77:
            raise ValueError('The selected checkpoint must export SOMA77')
        with np.load(folder / 'motion.npz', allow_pickle=False) as f:
            positions = f['joint_positions_world']
            time = f['timestamps_s']
            for i, person in enumerate(scene['instances']):
                key = (scene['family_id'], person['person_id'])
                value = (positions[:, i], time, person)
                if key in shared_people:
                    old = shared_people[key]
                    if not np.array_equal(old[0], value[0]) or not np.array_equal(old[1], value[1]) or old[2] != person:
                        raise ValueError('A shared dancer changed between count conditions')
                else:
                    shared_people[key] = value
        cameras = json.dumps(scene['cameras'], sort_keys=True)
        if scene['family_id'] in camera_by_group and camera_by_group[scene['family_id']] != cameras:
            raise ValueError('Cameras changed between count conditions')
        camera_by_group[scene['family_id']] = cameras
        # Renderer writes the detailed report; also independently count images
        # and arrays, and decode every image before declaring completion.
        pngs = sorted((folder / 'renders').glob('**/*.png'))
        from PIL import Image
        for p in pngs:
            with Image.open(p) as im:
                im.load()
                if im.size != (config['width'], config['height']):
                    raise ValueError('Unexpected image dimensions: ' + str(p))
        expected_scene_images = 5 * len(config['capture_times_s'])
        if len(pngs) != expected_scene_images:
            raise ValueError(f'{item["id"]}: expected {expected_scene_images} RGB images; found {len(pngs)}')
        render_report = json_read(folder / 'renders' / 'render_report.json')
        if render_report.get('status') != 'complete' or render_report.get('image_count') != expected_scene_images:
            raise ValueError('Renderer did not issue a complete, correctly counted result')
        for name, digest in render_report['inputs_sha256'].items():
            if sha256(folder / name) != digest:
                raise ValueError('Rendered scene inputs have changed: ' + name)
        annotations = sorted((folder / 'renders').glob('annotations_*.npz'))
        if len(annotations) != 5:
            raise ValueError('Expected one annotation archive per camera')
        this_projection_count = 0
        for p in annotations:
            with np.load(p, allow_pickle=False) as a:
                uv = a['uv_px']
                expected_shape = (len(config['capture_times_s']), scene['dancer_count'], 77, 2)
                if uv.shape != expected_shape:
                    raise ValueError('Unexpected projection dimensions: ' + str(p))
                this_projection_count += int(np.prod(uv.shape[:-1]))
        if not (folder / 'mujoco' / 'model.xml').is_file() or not (folder / 'mujoco' / 'reference.npz').is_file():
            raise ValueError('Missing MuJoCo reference files')
        import mujoco
        from export_mujoco import check_reference_velocity, _check_fk
        model = mujoco.MjModel.from_xml_path(str(folder / 'mujoco/model.xml'))
        with np.load(folder / 'mujoco/reference.npz', allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref['timestamps_s'], time)
            np.testing.assert_array_equal(ref['joint_positions_world'], positions)
            qpos = ref['qpos']
            fk = _check_fk(model, qpos, time, positions, ref['site_ids'])
            velocity = check_reference_velocity(model, qpos, ref['qvel'], time)
        camera_check=verify_camera_records(folder,scene,positions,time,render_report)
        image_count += len(pngs)
        projection_count += this_projection_count
        per_scene.append({'id': item['id'], 'rgb_images': len(pngs), 'joint_projection_records': this_projection_count, 'saved_fk': fk, 'saved_velocity': velocity, 'saved_cameras':camera_check})
    if image_count != expected['rgb_images'] or projection_count != expected['joint_projection_records']:
        raise ValueError('Dataset totals do not match the batch definition')
    return {'rgb_images': image_count, 'joint_projection_records': projection_count,
            'nested_count_conditions_match': True, 'scenes': per_scene}


def make_index_html(out, scene_index):
    # This is an offline gallery of actual rendered files, written only after
    # the complete dataset passes verification.
    import html
    cards = []
    for item in scene_index['scenes']:
        images = sorted((out / item['path'] / 'renders').glob('**/*.png'))
        img = images[0].relative_to(out).as_posix()
        cards.append(f'<section><h2>{html.escape(item["id"])}</h2><img src="{img}" alt="Rendered scene"><p>{item["count"]} dancers · {len(images)} images</p><a href="{item["path"]}/scene.json">Scene and sources</a></section>')
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>DanceMotion Kimodo Pilot</title><style>body{background:#101924;color:#ebf2fa;font:16px system-ui;margin:0;padding:32px}h1{margin-bottom:8px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:20px}section{background:#192738;border-radius:12px;padding:18px}img{width:100%;border-radius:6px}a{color:#87d7ee}p{color:#b5c4d4}</style><h1>DanceMotion · Kimodo pilot</h1><p>Matched dancer-count scenes · five views · kinematic motion references</p><main>'+''.join(cards)+'</main></html>'
    (out / 'index.html').write_text(page)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=HERE / 'config.json')
    p.add_argument('--output', type=Path)
    p.add_argument('--blender', default=os.environ.get('BLENDER_BIN', 'blender'))
    p.add_argument('--resume', action='store_true', help='Reuse only verified sources and completed scenes from the same configuration/code')
    p.add_argument('--plan', action='store_true', help='Show expected counts without generating or downloading models')
    args = p.parse_args()
    config = json_read(args.config)
    if args.plan:
        print(json.dumps({'model': config['model_id'], 'expected': expected_counts(config), 'counts_are_expected_not_generated': True}, indent=2))
        return
    if args.output is None:
        p.error('--output is required unless --plan is used')
    out = args.output.expanduser().resolve()
    if not shutil.which(args.blender):
        raise SystemExit('Blender executable not found. Set BLENDER_BIN to the Blender executable before starting.')
    try:
        import mujoco
    except ImportError as exc:
        raise SystemExit('MuJoCo is missing. Run bash setup.sh before launching the batch.') from exc
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit('Output already exists; choose a new directory or explicitly use --resume.')
    identity = {'config_sha256': config_hash(config), 'code_sha256': code_identity()}
    if args.resume and out.exists() and any(out.iterdir()):
        if not (out / 'run_identity.json').exists() or json_read(out / 'run_identity.json') != identity:
            raise SystemExit('Resume refused: configuration or pipeline code changed. Start a separate output directory.')
    out.mkdir(parents=True, exist_ok=True)
    json_write(out / 'run_identity.json', identity)
    json_write(out / 'config.json', config)
    json_write(out / 'expected.json', expected_counts(config))
    os.environ['TEXT_ENCODER_MODE'] = 'local'
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    stage = 'generation'
    try:
        from generate_sources import generate_sources
        from export_mujoco import export_scene
        sources = generate_sources(config, out)
        json_write(out / 'sources_index.json', sources)
        stage = 'scene_preparation'
        if args.resume and (out / 'scene_index.json').exists():
            scene_index = json_read(out / 'scene_index.json')
            for item in scene_index['scenes']:
                if set(item.get('input_sha256', {})) != {'scene.json', 'skeleton.json', 'motion.npz'}:
                    raise ValueError('Saved scene has an incomplete input inventory; refusing resume')
                for name, digest in item['input_sha256'].items():
                    if sha256(out / item['path'] / name) != digest:
                        raise ValueError('Saved scene input changed; refusing resume: ' + name)
        else:
            scene_index = prepare_scenes(config, sources, out)
        scene_results = []
        for item in scene_index['scenes']:
            folder = out / item['path']
            receipt = folder / 'completion.json'
            if args.resume and receipt.exists():
                completed = json_read(receipt)
                if all((folder / name).is_file() and sha256(folder / name) == digest for name, digest in completed['files'].items()):
                    print('VERIFIED_SCENE_REUSED', item['id'], flush=True)
                    scene_results.append(completed)
                    continue
                raise ValueError('Completed scene checksum mismatch; preserving files and refusing overwrite')
            stage = 'mujoco:' + item['id']
            scene = json_read(folder / 'scene.json')
            skeleton = json_read(folder / 'skeleton.json')
            with np.load(folder / 'motion.npz', allow_pickle=False) as f:
                motion = {k: f[k] for k in f.files}
            mjdir = folder / 'mujoco'
            # A partial previous stage is preserved under a distinct attempt.
            # Scientific input files are never edited to pass a stage.
            if mjdir.exists():
                mjdir.rename(folder / ('mujoco-partial-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%f')))
            mj_result = export_scene(scene, skeleton, motion, mjdir)
            stage = 'render:' + item['id']
            renderdir = folder / 'renders'
            if renderdir.exists():
                renderdir.rename(folder / ('renders-partial-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%f')))
            log_path = folder / 'blender.log'
            command = [args.blender, '--background', '--factory-startup', '--python-exit-code', '1', '--python', str(HERE / 'render_blender.py'), '--', '--scene', str(folder)]
            print('RENDER_SCENE', item['id'], flush=True)
            with log_path.open('w') as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            output_files = [x for x in folder.rglob('*') if x.is_file() and not any('partial-' in part for part in x.relative_to(folder).parts) and x != receipt]
            completed = {'scene_id': item['id'], 'mujoco': mj_result,
                         'files': {x.relative_to(folder).as_posix(): sha256(x) for x in output_files}}
            json_write(receipt, completed)
            scene_results.append(completed)
        stage = 'dataset_verification'
        observed = verify_outputs(out, scene_index, config)
        make_index_html(out, scene_index)
        report = {'status': 'complete', 'started_at': started, 'finished_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                  'model_id': config['model_id'], 'mujoco_version': mujoco.__version__, 'expected': expected_counts(config),
                  'observed': observed, 'scene_results': scene_results,
                  'dynamics_executed': False, 'controller_trained': False,
                  'scope': 'Generated kinematic motion, native MuJoCo FK checks, Blender images and geometric annotations'}
        json_write(out / 'report.json', report)
        print('DATASET_COMPLETE', out, flush=True)
        print(json.dumps(observed, indent=2))
    except Exception as exc:
        json_write(out / ('failure-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '.json'),
                   {'status': 'failed', 'stage': stage, 'error_type': type(exc).__name__, 'error': str(exc),
                    'started_at': started, 'traceback': traceback.format_exc(), 'outputs_preserved': True})
        raise


if __name__ == '__main__':
    main()
