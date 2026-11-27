"""Compose recorded instances, then reuse the existing exporter/capture/verifier.

smoke: fresh full animation plus 12 stills. sequence: reuse that accepted scene,
never rebake, and capture 25 samples. Counts derive from the instance list.
"""
from __future__ import annotations
import argparse
import copy
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED
from common import HERE, RECEIPT, require, strict_json, safe_path, sha, digest, encoded, publish, package_manifest, checkpoint_inputs, recheck

SMOKE_FRAMES = (401, 751, 1101)
SEQUENCE_FRAMES = tuple(range(701,801,4))
CAMERAS = ('room_NE','room_NW','room_SW','room_SE')


def names(name):
    require(isinstance(name,str) and __import__('re').fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',name)
            and name not in ('.','..'),'Unsafe output name')
    return {'name':name, 'work':'data/'+name,
            'request':f'data/{name}/instances.json', 'source':f'data/physics_{name}.json',
            'import':f'data/physics_{name}_import_report.json',
            'inspection':f'data/physics_{name}_inspection_report.json',
            'blend':f'scenes/physics_{name}_inspection.blend',
            'schedule':f'data/{name}/sequence_schedule.json',
            'smoke':f'capture_{name}_smoke', 'sequence':f'capture_{name}_sequence'}


def bind_shared(root):
    for directory in (root/'src',root/'tools/capture_step40'):
        if str(directory) not in sys.path:sys.path.insert(0,str(directory))
    modules=[]
    for name,rel in [('recorded_motion','src/recorded_motion.py'),
                     ('capture_core','tools/capture_step40/capture_core.py'),
                     ('capture_schedule','tools/capture_step40/capture_schedule.py')]:
        module=importlib.import_module(name)
        require(Path(module.__file__).resolve()==safe_path(root,rel,file=True),'Foreign runtime module: '+name)
        modules.append(module)
    return modules


def command(root, args):
    print('STEP52_EXECUTE '+' '.join(map(str,args)),flush=True)
    subprocess.run(list(map(str,args)),cwd=root,check=True)


def inspect_result(root,n,clip,receipt,cp,core):
    """Check declared native coverage and source binding; no geometry repair."""
    r=strict_json(safe_path(root,n['inspection'],file=True).read_bytes())
    prior=strict_json(safe_path(root,cp['inspection_report'],file=True).read_bytes())
    count=len(clip['motion']['instances']);samples=len(clip['frames'])
    require(r.get('status')=='INSPECTION_SCENE_VERIFIED' and r.get('verified_after_native_file_reopen') is True,
            'Native readback is incomplete')
    require(r.get('source_manifest')==n['source'] and r.get('source_sha256')==sha(safe_path(root,n['source'],file=True))
            and r.get('blend_file')==n['blend'] and r.get('blend_sha256')==sha(safe_path(root,n['blend'],file=True)),
            'Native source/file binding changed')
    require(r.get('fps')==100 and r.get('source_samples')==samples and r.get('person_count')==count
            and r.get('person_states_checked')==count*samples, 'Native population/sample coverage missing')
    require(r.get('fixed_camera_count')==4 and r.get('fixed_cameras')==prior['fixed_cameras']
            and r.get('inspection_camera')=='inspection_camera','Fixed recording cameras changed')
    require(r.get('blender_version')==prior['blender_version']=='5.0.1','Unqualified Blender version')
    require(r.get('sample_geometry_tolerance_m')==1e-6,'Geometry tolerance changed')
    core.check_geometry_audit(r['geometry_audit'],count*samples)
    require(r.get('inspection_move_other_object_transforms_unchanged') is True,'Inspector independence missing')
    native=r.get('box_stage',{}).get('native_checks',{})
    require(native.get('status')=='BOX_STAGE_NATIVE_VERIFIED'
            and native.get('perspective_projection_checks')==count*samples*32*4,
            'Native room/projection coverage missing')
    error=native.get('maximum_projection_error_px')
    require(type(error) in (int,float) and 0<=error<=.002 and native.get('projection_tolerance_px')==.002,
            'Native camera projection audit failed')
    require(r.get('recorded_motion')==receipt, 'Native instance provenance differs')
    return r


def verify_source(root,n,rm):
    clip=strict_json(safe_path(root,n['source'],file=True).read_bytes())
    receipt=rm.validate_recorded_clip(clip,root)
    imported=strict_json(safe_path(root,n['import'],file=True).read_bytes())
    for k,v in receipt.items():require(imported.get(k)==v,'Import receipt changed: '+k)
    require(imported.get('scene_sha256')==sha(safe_path(root,n['source'],file=True)), 'Imported source digest differs')
    require(imported.get('instance_request')==n['request']
            and imported.get('instance_request_sha256')==sha(safe_path(root,n['request'],file=True)), 'Instance request changed')
    expected,_=rm.compile_instances(root,strict_json(safe_path(root,n['request'],file=True).read_bytes()))
    require(expected==clip,'Instance request does not explain scene')
    # Recompute separation and framing from every source state, not a printed summary.
    from box_stage import measure_geometry
    require(measure_geometry(clip)==imported['geometry_measurements'],'Source geometry report differs')
    return clip,receipt,imported


def capture_plan(root,n,mode,core):
    frames=SMOKE_FRAMES if mode=='smoke' else SEQUENCE_FRAMES
    b=core.bind_inputs(root,n['inspection'],frames if mode=='smoke' else None,
                      schedule_file=n['schedule'] if mode=='sequence' else None)
    header=core.dataset_header(b,n[mode]);count=len(b['plan']['ids'])
    require(tuple(header['selected_source_frames'])==frames,'Capture schedule changed')
    require(len(header.get('recording_instances',{}).get('instances',[]))==count,'Missing image provenance registry')
    for f in header['frames']:
        for c in header['cameras'].values():
            for person in core.expected_image_people(f,c):
                require(all(v['in_image'] and v['within_clip'] for v in person['joints'].values()),
                        'Source joint outside fixed cameras')
    return b


def read_capture_result(root,n,mode,core):
    """One read-only capture verification boundary used before publication/reuse."""
    b=capture_plan(root,n,mode,core);cap=n[mode];base=f'data/{cap}'
    annotation_rel=base+'/annotations.json';capture_report_rel=base+'/report.json'
    annotations=strict_json(safe_path(root,annotation_rel,file=True).read_bytes())
    recorded=strict_json(safe_path(root,capture_report_rel,file=True).read_bytes())
    checked=core.verify_annotations(root,annotations,b)
    for k,v in checked.items():require(recorded.get(k)==v,'Capture report changed: '+k)
    require(recorded.get('annotations_sha256')==sha(safe_path(root,annotation_rel,file=True)), 'Annotation hash mismatch')
    expected_preview=core.preview_html(annotations);preview=annotations['preview']
    require(preview['path']==f'renders/{cap}/index.html' and preview['sha256']==digest(expected_preview)
            and safe_path(root,preview['path'],file=True).read_bytes()==expected_preview, 'Viewer mapping changed')
    return annotations,checked


def package_result(root,n,mode,cp,inputs,core,clip,receipt,native):
    """Recompute the shared capture contract before publishing the return bundle."""
    annotations,checked=read_capture_result(root,n,mode,core)
    cap=n[mode];base=f'data/{cap}'
    annotation_rel=base+'/annotations.json';capture_report_rel=base+'/report.json'
    preview=annotations['preview']
    expected_images=(12 if mode=='smoke' else 100);count=len(clip['motion']['instances'])
    require(checked['images']==expected_images and checked['people']==count
            and checked['image_joint_projection_checks']==expected_images*count*32, 'Incomplete capture')
    recheck(root,inputs);core.recheck_inputs(root,annotations['input_sha256'])
    summary={'schema':'dancemotion.recorded_instances_pipeline.v1',
        'status':'RECORDED_INSTANCES_SMOKE_VERIFIED' if mode=='smoke' else 'RECORDED_INSTANCES_SEQUENCE_VERIFIED',
        'person_count':count, 'person_ids':[v['id'] for v in clip['motion']['instances']],
        'unique_recording_count':len(clip['motion']['recordings']), 'source_samples':len(clip['frames']),
        'person_states':len(clip['frames'])*count, 'source_span_s':receipt['sample_span_s'],
        'source':n['source'],'inspection_report':n['inspection'],'blend_file':n['blend'],
        'capture_report':capture_report_rel,'images':checked['images'],
        'joint_projections':checked['image_joint_projection_checks'],
        'unique_3d_joint_positions':checked['unique_3d_joint_positions'],
        'source_frames':checked['source_frames'],'capture_schedule':checked['capture_schedule'],
        'original_clocks_preserved':True,'placements_declared':True,'fixed_cameras_unchanged':True,
        'coupled_dynamics':False,'simulation_steps_performed':0,'visibility_evaluated':False,
        'input_sha256':inputs,'native_geometry':native['geometry_audit'],
        'limitations':['Composed playback of independently simulated records, not interacting multi-person physics.',
            'Separation is conservatively checked at all 100 Hz samples; between-sample collision is not certified.',
            'IDs are supervisor metadata, not a learned tracking or visibility result.',
            'Current two source performances may be instanced 1--10 times; instance count is not motion diversity.',
            'Native execution and user visual acceptance remain distinct; no human impact or training approval.']}
    summary_rel=n['work']+'/'+mode+'_report.json';publish(safe_path(root,summary_rel),summary)
    paths={n['request'],n['source'],n['import'],n['inspection'],annotation_rel,capture_report_rel,
           preview['path'],summary_rel,n['work']+'/plan.json',RECEIPT,cp['inspection_report']}
    if mode=='sequence':paths.update([n['schedule'],n['work']+'/smoke_report.json'])
    paths.update(k for k in receipt['input_sha256'] if k.startswith('data/'))
    paths.update(image['path'] for image in annotations['images'])
    hashes={rel:sha(safe_path(root,rel,file=True)) for rel in sorted(paths)}
    archive=safe_path(root,f'data/{n["name"]}_{mode}_return.zip')
    manifest={'schema':'dancemotion.recorded_instances_return.v1','files':hashes,
        'excluded':['Native .blend (hash-bound readback included)','unselected images','dense physics telemetry'],
        'scope':'Complete source states and two original recordings; all images from this declared capture.'}
    with ZipFile(archive,'x',compression=ZIP_DEFLATED) as z:
        for rel in sorted(paths):z.write(safe_path(root,rel,file=True),rel)
        z.writestr('return_manifest.json',encoded(manifest))
    with ZipFile(archive) as z:
        require(z.testzip() is None and set(z.namelist())==paths|{'return_manifest.json'},'Return ZIP integrity failed')
        require(all(digest(z.read(rel))==h for rel,h in hashes.items()),'Return ZIP hashes differ')
    recheck(root,hashes);recheck(root,inputs)
    print(summary['status'],flush=True)
    print(f'People: {count} | Original samples: {len(clip["frames"])} | Images: {checked["images"]} | Projections: {checked["image_joint_projection_checks"]}',flush=True)
    print('STEP52_RETURN_PACKAGE_CREATED '+str(archive),flush=True)
    return summary


def prerequisites(root,n,mode,cp,request_relative):
    outputs=[f'data/{n[mode]}',f'renders/{n[mode]}',f'data/{n["name"]}_{mode}_return.zip']
    if mode=='smoke':outputs += [n['work'],n['source'],n['import'],n['inspection'],n['blend']]
    else:outputs += [n['schedule'],n['work']+'/sequence_report.json',n['work']+'/sequence_failure.json']
    for rel in outputs:require(not safe_path(root,rel).exists(),'Output occupied; preserve it: '+rel)
    if mode=='smoke':safe_path(root,request_relative,file=True)
    blender=shutil.which('blender')
    require(blender is not None,'Blender missing from PATH; no automatic installation')
    version=subprocess.run([blender,'--version'],check=True,capture_output=True,text=True).stdout.splitlines()[0]
    require(version.strip()=='Blender 5.0.1','Use accepted Blender 5.0.1; found '+version)
    return blender


def run(args):
    root=Path(args.project).resolve();n=names(args.output_name);mode=args.mode
    manifest=package_manifest();cp,inputs=checkpoint_inputs(root)
    request_rel=args.instances or str((HERE/'examples/instances_02.json').relative_to(root))
    blender=prerequisites(root,n,mode,cp,request_rel)
    if args.check_only:
        print('STEP52_PREREQUISITES_CHECKED',flush=True);return
    from install import check
    state,_=check(root);require(state=='after','Install Step52 before execution')
    rm,core,sch=bind_shared(root)
    inputs.update(core.check_dependencies(root))
    inputs.update(strict_json((HERE/'runtime.json').read_bytes()))
    migration=strict_json((HERE/'migration.json').read_bytes())
    inputs.update({rel:item['after'] for rel,item in migration['files'].items()})
    inputs[RECEIPT]=sha(safe_path(root,RECEIPT,file=True))
    for rel,h in manifest.items():inputs[str((HERE/rel).relative_to(root))]=h
    inputs[str((HERE/'SHA256SUMS.json').relative_to(root))]=sha(HERE/'SHA256SUMS.json')
    if mode=='smoke':
        request=rm.validate_instance_request(strict_json(safe_path(root,request_rel,file=True).read_bytes()))
        require(request['stage_source']==cp['stage_source'] and all(v['report']==cp['report'] and v['trial'] in cp['trials'] for v in request['instances']),
                'This acceptance workflow is bound to the two accepted whole-body source trials')
        inputs[request_rel]=sha(safe_path(root,request_rel,file=True))
        work=safe_path(root,n['work']);work.mkdir()
        publish(safe_path(root,n['request']),request)
        publish(work/'plan.json',{'instances':request,'source':n['source'],'smoke_frames':list(SMOKE_FRAMES),
            'sequence_frames':list(SEQUENCE_FRAMES),'sequence_fps':25,'camera_order':list(CAMERAS),
            'source_rate_hz':100,'coupled_dynamics':False,'input_sha256':inputs})
    else:
        smoke=strict_json(safe_path(root,n['work']+'/smoke_report.json',file=True).read_bytes())
        require(smoke.get('status')=='RECORDED_INSTANCES_SMOKE_VERIFIED','Complete smoke test required first')
        recheck(root,smoke['input_sha256'])
        inputs.update(smoke['input_sha256'])
        read_capture_result(root,n,'smoke',core)
    try:
        if mode=='smoke':
            command(root,[sys.executable,'-B','src/recorded_motion.py','--instances',n['request'],'--output-name','physics_'+n['name']])
        clip,receipt,imported=verify_source(root,n,rm)
        require(clip['stage']==strict_json(safe_path(root,cp['stage_source'],file=True).read_bytes())['stage'],'Stage changed')
        print('STEP52_RECORDINGS_AND_PLACEMENTS_VERIFIED',flush=True)
        if mode=='smoke':
            command(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                '--python','src/inspection_scene.py','--',n['source'],'--output-name','physics_'+n['name']+'_inspection','--viewport-shading','rendered'])
        native=inspect_result(root,n,clip,receipt,cp,core)
        print('STEP52_ALL_PERSON_SAMPLES_NATIVE_VERIFIED',flush=True)
        if mode=='sequence':
            req={'schema':sch.REQUEST_SCHEMA,'source_manifest':n['source'],'source_sha256':sha(safe_path(root,n['source'],file=True)),
                 'source_fps':100,'source_frames':list(SEQUENCE_FRAMES),'presentation_fps':25,'camera_order':list(CAMERAS)}
            publish(safe_path(root,n['schedule']),sch.validate_request(req))
        capture_plan(root,n,mode,core)
        selection=['--frames',','.join(map(str,SMOKE_FRAMES))] if mode=='smoke' else ['--schedule',n['schedule']]
        command(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                      '--python','tools/capture_step40/capture.py','--','--project',str(root),
                      '--inspection-report',n['inspection'],'--output-name',n[mode],*selection])
        command(root,[sys.executable,'-B','tools/capture_step40/verify.py','--project',str(root),'--output-name',n[mode]])
        package_result(root,n,mode,cp,inputs,core,clip,receipt,native)
    except Exception as error:
        failure=safe_path(root,n['work']+'/'+mode+'_failure.json')
        if failure.parent.is_dir() and not failure.exists():
            publish(failure,{'status':'STEP52_EXECUTION_FAILED','mode':mode,'error':str(error),
                             'traceback':traceback.format_exc(),'partial_outputs_preserved':True})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['smoke','sequence'])
    p.add_argument('--project',default='.')
    p.add_argument('--output-name',default='step52')
    p.add_argument('--instances',help='Explicit project-relative instance request; smoke only')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    require(not(args.mode=='sequence' and args.instances),'Sequence uses the accepted smoke scene, not a new instance request')
    run(args)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print('STEP52_STOP: '+str(error),flush=True);raise
