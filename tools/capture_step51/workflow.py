#!/usr/bin/env python3
"""Whole-body recording -> existing native exporter -> existing scheduled capture.

This orchestrator owns provenance and output publication, not geometry, rendering,
projection, or playback. It never imports a physics engine or modifies recordings.
"""
from __future__ import annotations
import argparse
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED
from common import (HERE, RECEIPT, require, strict_json, safe_path, sha, digest,
                    publish, encoded, package_manifest, checkpoint_inputs, recheck)

SOURCE = 'data/physics_step51.json'
IMPORT_REPORT = 'data/physics_step51_import_report.json'
INSPECTION_REPORT = 'data/physics_step51_inspection_report.json'
BLEND = 'scenes/physics_step51_inspection.blend'
SCHEDULE = 'data/step51/schedule.json'
CAPTURE = 'capture_step51'
RETURN = 'data/step51_return.zip'
FRAMES = tuple(range(701, 801, 4))
PRESENTATION_FPS = 25
CAMERAS = ('room_NE','room_NW','room_SW','room_SE')


def vacant_outputs(root):
    paths = ('data/step51', SOURCE, IMPORT_REPORT, INSPECTION_REPORT, BLEND,
             'data/'+CAPTURE, 'renders/'+CAPTURE, RETURN)
    for rel in paths:
        require(not safe_path(root,rel).exists(), 'Output already exists; preserve it: '+rel)
    return paths


def execute(root, args):
    print('STEP51_EXECUTE '+ ' '.join(str(x) for x in args),flush=True)
    subprocess.run([str(x) for x in args], cwd=root,
                   env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},check=True)


def load_shared(root):
    # Only hash-verified installed source; preserve the one original implementation.
    import importlib
    paths = (root/'tools/capture_step40', root/'src')
    for path in reversed(paths):
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    modules = {}
    for name, path in [('recorded_motion',root/'src/recorded_motion.py'),
                       ('capture_core',root/'tools/capture_step40/capture_core.py'),
                       ('capture_schedule',root/'tools/capture_step40/capture_schedule.py')]:
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve()==path.resolve(), 'Foreign shared module: '+name)
        module=importlib.import_module(name)
        require(Path(module.__file__).resolve()==path.resolve(),'Wrong shared module: '+name)
        modules[name]=module
    return modules['recorded_motion'], modules['capture_core'], modules['capture_schedule']


def make_schedule(clip, source_sha):
    require(clip.get('fps')==100 and len(clip.get('frames',[]))==1401,'Expected full 100 Hz whole-body recording')
    require(all(clip['frames'][i]['frame']==i+1 for i in range(1401)), 'Source sample index changed')
    return {'schema':'dancemotion.capture_schedule_request.v1','source_manifest':SOURCE,
            'source_sha256':source_sha,'source_fps':100,'source_frames':list(FRAMES),
            'presentation_fps':PRESENTATION_FPS,'camera_order':list(CAMERAS)}


def verify_import(root, cp, rm):
    clip=strict_json(safe_path(root,SOURCE,file=True).read_bytes())
    receipt=strict_json(safe_path(root,IMPORT_REPORT,file=True).read_bytes())
    actual=rm.validate_recorded_clip(clip,root)
    require(actual['trial']==cp['trial'] and actual['samples']==cp['canonical_samples']==1401,
            'Wrong imported recording')
    require(actual['sample_span_s']==14.0 and actual['stored_timestamps_preserved'] is True
            and actual['person_states_exactly_preserved'] is True,'Original recording not retained')
    require(receipt['scene_sha256']==sha(safe_path(root,SOURCE,file=True))
            and receipt['input_sha256']==actual['input_sha256'],'Import report does not match source')
    require(receipt['retargeting_or_floor_repair'] is False
            and receipt['simulation_steps_performed']==0,'Unexpected import operation')
    for field in ('trial','person_id','samples','source_motion_verdict','first_recorded_time_s','last_recorded_time_s'):
        require(receipt[field]==actual[field],'Import report changed: '+field)
    old_source=strict_json(safe_path(root,cp['stage_source'],file=True).read_bytes())
    require(clip['stage']==old_source['stage'],'Room/camera/lighting specification changed')
    return clip, receipt


def verify_inspection(root, cp, clip):
    r=strict_json(safe_path(root,INSPECTION_REPORT,file=True).read_bytes())
    previous=strict_json(safe_path(root,cp['previous_inspection_report'],file=True).read_bytes())
    require(r.get('status')=='INSPECTION_SCENE_VERIFIED'
            and r.get('verified_after_native_file_reopen') is True, 'Incomplete native readback')
    require(r.get('source_manifest')==SOURCE and r.get('source_sha256')==sha(safe_path(root,SOURCE,file=True))
            and r.get('blend_file')==BLEND and r.get('blend_sha256')==sha(safe_path(root,BLEND,file=True)),
            'Native export source/file binding differs')
    require(r.get('fps')==100 and r.get('source_samples')==1401 and r.get('person_count')==1
            and r.get('person_states_checked')==1401,'Incomplete native sample coverage')
    require(r.get('fixed_camera_count')==4 and r.get('fixed_cameras')==previous['fixed_cameras']
            and r.get('inspection_camera')=='inspection_camera','Fixed recording rig changed')
    require(r.get('blender_version')==previous['blender_version']=='5.0.1','Unqualified Blender version')
    require(r.get('sample_geometry_tolerance_m')==1e-6,'Geometry tolerance changed')
    audit=r.get('geometry_audit',{})
    require(audit.get('shoe_vertices_checked')==1401*172
            and audit.get('body_primitives_checked')==1401*67,'Native geometry coverage changed')
    for key in ('max_shoe_vertex_error_m','max_body_transform_error_m','max_shoe_clearance_error_m'):
        value=audit.get(key)
        require(type(value) in (float,int) and 0<=value<=1e-6,'Native geometry discrepancy: '+key)
    require(r.get('inspection_move_other_object_transforms_unchanged') is True,'Inspector independence missing')
    require(r.get('box_stage',{}).get('native_checks',{}).get('status')=='BOX_STAGE_NATIVE_VERIFIED',
            'Missing room/camera verification')
    recorded=r.get('recorded_motion',{})
    require(recorded.get('trial')==cp['trial'] and recorded.get('samples')==1401
            and recorded.get('input_sha256',{}).get(cp['canonical_file'])==cp['canonical_sha256']
            and recorded.get('person_states_exactly_preserved') is True,
            'Native report references a different physical recording')
    return r


def verify_capture_plan(root, core):
    b=core.bind_inputs(root,INSPECTION_REPORT,schedule_file=SCHEDULE)
    header=core.dataset_header(b,CAPTURE)
    s=header['capture_schedule']
    require(s['sample_count']==25 and s['image_count']==100
            and s['presentation_duration_seconds']==1.0,'Capture workload changed')
    require(tuple(header['selected_source_frames'])==FRAMES,'Capture selection changed')
    for frame in header['frames']:
        for camera in header['cameras'].values():
            for person in core.expected_image_people(frame,camera):
                require(all(j['in_image'] and j['within_clip'] for j in person['joints'].values()),
                        'Joint falls outside fixed recording camera')
    core.recheck_inputs(root,b['input_sha256'])
    return b,header


def package_result(root, cp, inputs, core, native, import_receipt):
    annotations_rel='data/'+CAPTURE+'/annotations.json'
    capture_report_rel='data/'+CAPTURE+'/report.json'
    a=strict_json(safe_path(root,annotations_rel,file=True).read_bytes())
    report=strict_json(safe_path(root,capture_report_rel,file=True).read_bytes())
    require(report.get('status')=='FIXED_CAMERA_SEQUENCE_VERIFIED'
            and report.get('images')==100 and report.get('image_joint_projection_checks')==3200
            and report.get('unique_3d_joint_positions')==800,'Complete sequence report required')
    require(report.get('annotations_sha256')==sha(safe_path(root,annotations_rel,file=True)),
            'Verified annotations changed')
    require(a.get('inspection_report')==INSPECTION_REPORT and a.get('source_manifest')==SOURCE
            and a.get('selected_source_frames')==list(FRAMES),'Captured another source/schedule')
    require(a.get('capture_schedule',{}).get('camera_order')==list(CAMERAS)
            and a['capture_schedule']['presentation_fps']==25,'Camera or clock mismatch')
    preview=a.get('preview',{})
    require(preview.get('path')=='renders/'+CAPTURE+'/index.html','Wrong preview path')
    require(sha(safe_path(root,preview['path'],file=True))==preview['sha256'], 'Preview changed')
    image_hashes={row['path']:row['file']['sha256'] for row in a['images']}
    expected=[(f,c) for f in FRAMES for c in CAMERAS]
    require([(row['source_frame'],row['camera_id']) for row in a['images']]==expected,
            'Missing, duplicated, or reordered image grid')
    require(len(image_hashes)==100,'Image paths must be unique')
    core.recheck_inputs(root,a['input_sha256']);recheck(root,inputs);recheck(root,image_hashes)
    summary={'schema':'dancemotion.whole_body_capture_integration.v1',
             'status':'WHOLE_BODY_IMAGE_LABEL_PIPELINE_VERIFIED',
             'source_trial':cp['trial'],'source_motion_verdict':import_receipt['source_motion_verdict'],
             'canonical_samples_preserved':1401,'source_sample_rate_hz':100,'source_sample_span_s':14.0,
             'native_blend':BLEND,'native_readback_report':INSPECTION_REPORT,
             'fixed_camera_signatures_unchanged':True,'stage_and_lighting_unchanged':True,
             'geometry_tolerance_m':1e-6,'projection_tolerance_px':core.PROJECTION_TOLERANCE_PX,
             'capture_report':capture_report_rel,'source_frames':list(FRAMES),'presentation_fps':25,
             'presentation_duration_s':1.0,'images':100,'joint_projections':3200,
             'original_timestamps_preserved':True,'simulation_steps_performed':0,
             'source_pose_repair':False,'visibility_evaluated':False,'inputs_unchanged':True,
             'native_geometry':native['geometry_audit'],
             'input_sha256':inputs,
             'limitations':['Sampled reproduction, not continuous-time truth or human biomechanical validation.',
                            'Entire 14-second motion exists in Blender; RGB is only the declared 1-second excerpt.',
                            'Joint centers are simulator geometry; visibility and learned perception unmeasured.',
                            'Visual playback and synchronized viewer acceptance remain operator checks.',
                            'Existing impact-model defect is unchanged. No automatic training-data approval.']}
    summary_rel='data/step51/report.json';publish(safe_path(root,summary_rel),summary)
    rels=[SOURCE,IMPORT_REPORT,INSPECTION_REPORT,annotations_rel,capture_report_rel,preview['path'],
          SCHEDULE,'data/step51/plan.json',summary_rel,RECEIPT,
          cp['report'],cp['canonical_file'],cp['model_file'],cp['stage_source'],cp['previous_inspection_report']]
    rels+=list(image_hashes)
    require(len(rels)==len(set(rels)),'Duplicate return artifact')
    hashes={rel:sha(safe_path(root,rel,file=True)) for rel in rels}
    packet_manifest={'schema':'dancemotion.whole_body_capture_return.v1','files':hashes,
                     'excluded':['native .blend (hash and readback report included)', 'unselected images', 'dense physics traces'],
                     'scope':'Full canonical source and all selected RGB/labels; native evidence came from local Blender.'}
    archive=safe_path(root,RETURN)
    with ZipFile(archive,'x',compression=ZIP_DEFLATED) as z:
        for rel in rels:z.write(safe_path(root,rel,file=True),rel)
        z.writestr('return_manifest.json',encoded(packet_manifest))
    with ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist())==len(rels)+1
                and set(z.namelist())==set(rels)|{'return_manifest.json'},'Return ZIP failed integrity check')
        require(all(digest(z.read(rel))==h for rel,h in hashes.items()),'Return ZIP content hash mismatch')
    recheck(root,hashes);recheck(root,inputs)
    print('WHOLE_BODY_IMAGE_LABEL_PIPELINE_VERIFIED',flush=True)
    print('Blender: 1401 recorded samples, 14-second span, 4 fixed cameras + inspector.',flush=True)
    print('Capture: 25 original samples x 4 cameras = 100 images; 3200 joint projections.',flush=True)
    print('STEP51_RETURN_PACKAGE_CREATED '+str(archive),flush=True)
    return summary


def run(root, *, check_only=False):
    root=Path(root).resolve();package_hashes=package_manifest();vacant_outputs(root)
    cp,checkpoint_hashes=checkpoint_inputs(root)
    blender=shutil.which('blender')
    require(blender is not None,'Blender executable missing from PATH; do not install automatically')
    version=subprocess.run([blender,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
    require(version.strip()=='Blender 5.0.1','Use the accepted Blender 5.0.1 runtime, found '+version)
    if check_only:
        print('STEP51_PREREQUISITES_CHECKED (outputs unused; recording and Blender version bound)',flush=True);return
    from install import check
    state,_=check(root);require(state=='after','Install the declared recording-input update first')
    rm,core,sch=load_shared(root)
    inputs={**checkpoint_hashes,**core.check_dependencies(root)}
    for rel,h in package_hashes.items():
        inputs[str((HERE/rel).relative_to(root))]=h
    inputs[str((HERE/'SHA256SUMS.json').relative_to(root))]=sha(HERE/'SHA256SUMS.json')
    for path in (root/'tools/capture_step40').iterdir():
        if path.is_file() and path.suffix in ('.py','.js','.json'):
            inputs[str(path.relative_to(root))]=sha(path)
    inputs[RECEIPT]=sha(safe_path(root,RECEIPT,file=True))
    out=safe_path(root,'data/step51');out.mkdir(parents=True,exist_ok=False)
    phase='import'
    try:
        execute(root,[sys.executable,'-B','src/recorded_motion.py','--report',cp['report'],
                      '--trial',cp['trial'],'--stage-source',cp['stage_source'],'--output-name','physics_step51'])
        clip,import_receipt=verify_import(root,cp,rm)
        schedule=sch.validate_request(make_schedule(clip,sha(safe_path(root,SOURCE,file=True))))
        publish(safe_path(root,SCHEDULE),schedule)
        plan={'schema':'dancemotion.whole_body_capture_plan.v1','source_trial':cp['trial'],
              'recording_samples':1401,'source_span_s':14.0,'source_fps':100,
              'capture_schedule':schedule,'native_export':BLEND,'capture_output':CAPTURE,
              'geometry_tolerance_m':1e-6,'projection_tolerance_px':core.PROJECTION_TOLERANCE_PX,
              'simulation_steps':0,'prior_inputs_preserved':inputs}
        publish(out/'plan.json',plan)
        print('STEP51_RECORDING_AND_SCHEDULE_VERIFIED',flush=True)
        phase='native_export'
        execute(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                      '--python','src/inspection_scene.py','--',SOURCE,'--output-name','physics_step51_inspection',
                      '--viewport-shading','rendered'])
        native=verify_inspection(root,cp,clip);recheck(root,inputs)
        print('STEP51_FULL_RECORDING_NATIVE_VERIFIED',flush=True)
        phase='capture_plan'
        verify_capture_plan(root,core)
        print('STEP51_CAPTURE_PLAN_VERIFIED frames=701,705,...,797 cameras=4 images=100',flush=True)
        phase='native_capture'
        execute(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                      '--python','tools/capture_step40/capture.py','--','--project',str(root),
                      '--inspection-report',INSPECTION_REPORT,'--schedule',SCHEDULE,'--output-name',CAPTURE])
        phase='independent_capture_verification'
        execute(root,[sys.executable,'-B','tools/capture_step40/verify.py','--project',str(root),'--output-name',CAPTURE])
        phase='return_package'
        package_result(root,cp,inputs,core,native,import_receipt)
    except Exception as error:
        failure={'status':'STEP51_PIPELINE_STOPPED','phase':phase,'error_type':type(error).__name__,
                 'error':str(error),'partial_outputs_preserved':True,'traceback':traceback.format_exc()}
        if not (out/'failure.json').exists():publish(out/'failure.json',failure)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--check-only',action='store_true');a=p.parse_args()
    run(Path(a.project).expanduser().resolve(),check_only=a.check_only)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print('STEP51_STOP: '+str(error),flush=True);raise
