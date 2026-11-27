"""Verify the three native captures and remeasure their occlusion from bound meshes."""
from __future__ import annotations
import argparse, copy
from dm60_common import *
from dm60_plan import qualification, witness_trace, validate_transition
from dm60_catalog import catalog, check_reader


def verify_capture(root, modules, data, bundle=None):
    core = modules['capture_core']; annrel = 'data/'+CAPTURE+'/annotations.json'
    ann = read(root, annrel)
    require(read(root, REQUEST) == camera_request(), 'Camera request changed')
    if bundle is None:
        bundle = core.bind_inputs(root, INSPECTION, FRAMES, camera_request_file=REQUEST)
    result = core.verify_annotations(root, ann, bundle)
    saved = read(root, 'data/'+CAPTURE+'/report.json')
    require(all(saved.get(k)==v for k,v in result.items()), 'Capture report differs from independent recheck')
    require(saved.get('annotations_sha256')==sha(safe(root,annrel)), 'Capture report detached from annotations')
    require(ann['selected_source_frames']==list(FRAMES) and ann['camera_order']==[CAMERA], 'Wrong capture work')
    require(len(ann['images'])==3 and ann['render_settings']==data['render_settings'], 'Appearance changed or unexpected image count')
    preview = core.preview_html(ann)
    require(ann['preview']['path']=='renders/'+CAPTURE+'/index.html' and ann['preview']['sha256']==digest(preview)
            and safe(root,ann['preview']['path']).read_bytes()==preview, 'Capture preview changed')
    samples = {r['source_frame']:r for r in ann['native_checks']['camera_addition']['samples']}
    require(sorted(samples)==list(PATH_FRAMES), 'Missing native path sample')
    for f,r in samples.items():
        old = data['frames'][f]['native']
        require(r['time_seconds']==old['time_seconds'] and r['original_snapshot']==old['original_snapshot']
                and r['materials']==old['materials'], 'New camera changed original scene or material evidence')
    base = read(root,'data/capture_step52_sequence/annotations.json')
    require(ann['recording_instances']==base['recording_instances'], 'Recorded performance provenance changed')
    return ann, result


def measured_views(root, data, modules, ann, progress=False):
    """Actual new calibration + accepted evaluated geometry; no native renderer here."""
    io = modules['dm55_io']; core = modules['capture_core']; measure = modules['dm59_measure']
    session = next(iter(data['catalog'].supervision['sessions']))
    stream = io.object_id('stream',[session,CAMERA]); records = {}
    for frame, image in zip(FRAMES, ann['images']):
        require(image['source_frame']==frame and image['camera_id']==CAMERA, 'Unexpected new view')
        fr = data['frames'][frame]; wid = fr['world_id']
        vid = io.object_id('view',[wid,CAMERA]); oid = io.object_id('obs',[stream,image['time_seconds'],image['file']['sha256']])
        calibration = ann['camera_samples'][str(frame)][CAMERA]
        ev = load_frame(root,data,modules,frame)
        snapshot = modules['dm54_geometry'].snapshot_from_evidence(ev)
        require(snapshot==image['native_witness']['original_snapshot_before']==image['native_witness']['original_snapshot_after'],
                'Retained mesh evidence does not describe rendered scene')
        view = {'id':vid,'observation_id':oid,'camera_id':CAMERA,'camera':calibration,'image':image}
        records[frame] = measure.measure_frame(fr,[view],ev,data['material_plan'],modules)
        if progress: print(f'STEP60_MEASURED_NEW_VIEW frame={frame} joint_rays=64 surface_rays={len(data["material_plan"]["samples"])}',flush=True)
    return records


def check_new_transition(root,data,modules,records):
    # Use each independently verified fixed view at the same world and timestamp.
    new, fixed = {}, {}
    for f in FRAMES:
        views = records[f]['views']; require(len(views)==1,'More than one new camera record')
        v = next(iter(views.values())); require(v['camera_id']==CAMERA,'Wrong measured camera')
        new[f] = v['surface_samples']; fixed[f] = {}
        existing = read(root,PRIOR+f'/evidence_{f:06d}.json')
        require(existing['world_sample_id']==records[f]['world_sample_id']==data['frames'][f]['world_id'], 'Cross-scene evidence')
        require(existing['time_seconds']==records[f]['time_seconds']==data['frames'][f]['truth']['time_seconds'], 'Cross-time evidence')
        for r in existing['views'].values():
            if r['camera_id'].startswith('room_'): fixed[f][r['camera_id']] = r['surface_samples']
    return validate_transition(new,fixed)


def measure(root,data,modules,ann):
    records = measured_views(root,data,modules,ann,True)
    witnesses = check_new_transition(root,data,modules,records)
    cal = {r['source_frame']:r['sampled_cameras'][CAMERA] for r in ann['native_checks']['camera_addition']['samples']}
    trace = witness_trace(root,data,modules,cal)
    samples=[]
    for f,record in records.items():
        rel=WORK+f'/evidence_{f:06d}.json';publish(safe(root,rel,False),record)
        s=data['mesh_records'][f]
        samples.append({'source_frame':f,'time_seconds':data['frames'][f]['truth']['time_seconds'],
                        'evidence_file':rel,'evidence_sha256':sha(safe(root,rel)),
                        'reused_mesh_file':s['mesh_file'],'reused_mesh_sha256':s['mesh_sha256']})
    summary={'schema':'dancemotion.step60.obstruction_measurement.v1','status':'CROSS_PERSON_OBSTRUCTION_MEASURED',
             'samples':samples,'locked_witnesses':witnesses,'native_pose_witness_trace':trace,
             'new_joint_queries':192,'new_surface_queries':3*len(data['material_plan']['samples']),
             'reused_mesh_snapshots':25,'native_mesh_extractions':0,'first_surface_algorithm':'unchanged Step54/Step59 predicate',
             'complete_targets_retained':True,'learned_inference':False}
    publish(safe(root,WORK+'/measurements.json',False),summary)
    return summary


def verify(root, write=False, *, bundle=None):
    package_check();checkpoint(root);modules=bind(root);data=accepted(root,modules)
    for rel in (WORK+'/failure.json','data/'+CAPTURE+'/failure.json'):
        require(not safe(root,rel,False).exists(),'Do not publish success over a failure artifact')
    planned=qualification(root,data,modules)
    require(read(root,WORK+'/preflight.json')==strict(encoded(planned)), 'Pre-render qualification changed')
    ann,result=verify_capture(root,modules,data,bundle)
    actual=read(root,WORK+'/measurements.json'); records=measured_views(root,data,modules,ann)
    require(actual.get('schema')=='dancemotion.step60.obstruction_measurement.v1'
            and actual.get('status')=='CROSS_PERSON_OBSTRUCTION_MEASURED','Incomplete obstruction measurement')
    require([s['source_frame'] for s in actual['samples']]==list(FRAMES),'Missing measurement frame')
    for f,s in zip(FRAMES,actual['samples']):
        rel=WORK+f'/evidence_{f:06d}.json'
        require(s['evidence_file']==rel and s['time_seconds']==data['frames'][f]['truth']['time_seconds'], 'Measurement frame mismatch')
        require(sha(safe(root,rel))==s['evidence_sha256'],'Measurement hash changed')
        require(s['reused_mesh_file']==data['mesh_records'][f]['mesh_file']
                and s['reused_mesh_sha256']==data['mesh_records'][f]['mesh_sha256'],'Wrong reused mesh')
        modules['dm54_geometry'].close_records(read(root,rel),records[f])
        print(f'STEP60_NEAREST_HIT_RECHECK frame={f} new_view={CAMERA}',flush=True)
    witnesses=check_new_transition(root,data,modules,records)
    modules['dm54_geometry'].close_records(actual['locked_witnesses'],witnesses)
    cal={r['source_frame']:r['sampled_cameras'][CAMERA] for r in ann['native_checks']['camera_addition']['samples']}
    trace=witness_trace(root,data,modules,cal)
    modules['dm54_geometry'].close_records(actual['native_pose_witness_trace'],strict(encoded(trace)))
    require(actual['new_joint_queries']==192 and actual['new_surface_queries']==2484 and
            actual['reused_mesh_snapshots']==25 and actual['native_mesh_extractions']==0 and
            actual['complete_targets_retained'] is True and actual['learned_inference'] is False,'Wrong measurement scope')
    cat=catalog(root,data,modules);counts=check_reader(root,cat,data,modules)
    from dm60_review import render_page
    docs={'observations':cat.observations,'supervision':cat.supervision,
          'artifacts':{'schema':'dancemotion.artifact_registry.v1','items':cat.assets}}
    for name,value in docs.items():
        p=safe(root,WORK+'/'+name+'.json',False)
        if write:publish(p,value)
        else:require(read(root,WORK+'/'+name+'.json')==value,'Index changed: '+name)
    html=render_page(root,cat,data,modules)
    for rel,raw in [(VIEW+'/index.html',html),(VIEW+'/review.js',safe(HERE,'review.js').read_bytes())]:
        if write:publish(safe(root,rel,False),raw)
        else:require(safe(root,rel).read_bytes()==raw,'Review page changed')
    checkpoint(root)
    hashes={p.relative_to(root).as_posix():sha(p) for folder in (WORK,VIEW,'data/'+CAPTURE,'renders/'+CAPTURE)
            for p in safe(root,folder,False).rglob('*') if p.is_file() and p.relative_to(root).as_posix()!=WORK+'/report.json'}
    report={'schema':'dancemotion.step60.cross_person_occlusion.v1','status':'CROSS_PERSON_OCCLUSION_SMOKE_VERIFIED',
            'counts':counts,'capture':result,'locked_witnesses':witnesses,'framing_and_clearance':planned['framing_and_clearance'],
            'camera_request_sha256':sha(safe(root,REQUEST)),'output_sha256':hashes,
            'geometry_tolerance_m':1e-6,'projection_tolerance_px':.002,'surface_endpoint_tolerance_m':1e-7,
            'source_replacements':[],'sources_unchanged':True,'physics_steps':0,'original_blend_saved':False,
            'verification':'Recomputed on accepted copied native meshes; capture fingerprints bind them to the new images. Same inherited intersector.',
            'limitations':['Three new RGB times; not continuous video or full-person invisibility.',
                'Four selected persistent material witnesses; sparse surface samples are not dense visibility masks.',
                'Truth-informed camera design is an intentional curriculum fixture, not held-out learned performance.',
                'Exact grouping, pose and correspondence are supervisor truth, not inferred fusion.',
                'Saved-sample camera clearance, not continuous swept collision certification.',
                'All complete targets remain truth; exposure does not make internal joint centers directly observed.']}
    if write:publish(safe(root,WORK+'/report.json',False),report)
    else:require(read(root,WORK+'/report.json')==report,'Saved Step60 report changed')
    print('CROSS_PERSON_OCCLUSION_SMOKE_VERIFIED',flush=True)
    print('New images: 3 | Reused fixed images: 12 | Persistent witnesses: 4 | New surface rays: 2484',flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--check-only',action='store_true');a=p.parse_args()
    verify(Path(a.project).expanduser().resolve(),not a.check_only)
