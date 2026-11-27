"""Declared camera sampling for the existing renderer, not another render path.

All signatures are sampled at the exact source timestamp. Verified fixed cameras
are constant samples. Added cameras use a prescribed quintic translation looking
at a fixed world point; this is not tracking an actor with oracle pose feedback.
"""
from __future__ import annotations
import copy
import math
import re
import capture_core as c

SCHEMA = 'dancemotion.capture_camera_request.v1'
DOMAIN_SCHEMA = 'dancemotion.capture_camera_request.v2'
CAPTURE_SCHEMA = 'dancemotion.sampled_camera_geometric_capture.v1'
POSE_TOLERANCE = 2e-6
MIN_MARGIN = .03
MIN_CLEARANCE_M = .20


def validate_request(value, bundle):
    keys={'schema','source_manifest','source_sha256','inspection_report','inspection_report_sha256',
          'baseline_annotations','baseline_annotations_sha256','camera_order','added_cameras'}
    c.require(type(value) is dict and value.get('schema') in (SCHEMA, DOMAIN_SCHEMA), 'Unsupported camera request')
    if value['schema'] == DOMAIN_SCHEMA:
        keys = keys | {'framing_requirements'}
    c.require(set(value)==keys,'Unexpected camera request fields')
    c.require(value['source_manifest']==bundle['source_relative'] and value['source_sha256']==bundle['report']['source_sha256'],
              'Camera trajectory belongs to another recording')
    c.require(value['inspection_report']==bundle['report_relative'] and
              value['inspection_report_sha256']==bundle['input_sha256'][bundle['report_relative']], 'Wrong inspection receipt')
    c.safe_path(bundle['root'],value['baseline_annotations'])
    c.require(re.fullmatch('[0-9a-f]{64}',value['baseline_annotations_sha256']) is not None,'Invalid baseline hash')
    cameras=value['added_cameras'];order=value['camera_order']
    c.require(isinstance(cameras,list) and 1<=len(cameras)<=16,'Expected a bounded list of added cameras')
    ids=[]
    optics=set(next(iter(bundle['report']['fixed_cameras'].values())))-{'matrix_world'}
    for row in cameras:
        c.require(set(row)=={'id','optics','trajectory'},'Unexpected camera fields')
        name=c.output_name(row['id']);c.require(name not in (*c.CAMERAS,'inspection_camera'),'Cannot replace a source camera')
        c.require(name not in ids,'Duplicate camera identity');ids.append(name)
        c.require(set(row['optics'])==optics,'Unexpected optics fields')
        c.require(row['optics']['resolution']==bundle['clip']['stage']['capture_rig']['resolution'],'Camera resolution differs')
        p=row['trajectory']
        legacy = p.get('schema') == 'dancemotion.fixed_target_quintic_translation.v1'
        c.require(legacy or p.get('schema') == 'dancemotion.look_at_pose_knots.v1', 'Unsupported camera trajectory')
        c.require(set(p) == ({'schema','target_m','knots'} if legacy else {'schema','knots'}), 'Unexpected trajectory fields')
        c.require(legacy or value['schema'] == DOMAIN_SCHEMA, 'Pose knots require a versioned camera request')
        if legacy: point(p['target_m'])
        knots=p['knots'];c.require(isinstance(knots,list) and 1<=len(knots)<=32,'Invalid trajectory knots')
        prev=None
        for k in knots:
            c.require(set(k)==({'time_seconds','location_m'} if legacy else {'time_seconds','location_m','target_m'}), 'Unexpected knot fields')
            point(k['location_m']); target = p['target_m'] if legacy else k['target_m']; point(target)
            t=k['time_seconds'];c.require(c.finite_number(t) and (prev is None or t>prev),'Invalid trajectory clock');prev=t
            look_at(k['location_m'],target)
        # A single knot is a constant pose. Multiple knots define their supported interval.
        if len(knots)>1:
            c.require(knots[0]['time_seconds']<=bundle['selected'][0]['time_seconds'] and
                      bundle['selected'][-1]['time_seconds']<=knots[-1]['time_seconds'],'Capture outside declared trajectory')
        c.calibration(ideal_signature(row,bundle['selected'][0]['time_seconds']))
    c.require(isinstance(order,list) and order and len(order)==len(set(order)) and set(order)<=set(ids)|set(c.CAMERAS),
              'Invalid capture camera inventory')
    c.require(set(ids)<=set(order),'Unused camera declaration')
    if value['schema'] == DOMAIN_SCHEMA:
        requirements = value['framing_requirements']
        c.require(type(requirements) is dict and set(requirements) <= set(ids), 'Framing constraints must name declared added cameras')
        for name, margin in requirements.items():
            c.require(c.finite_number(margin) and MIN_MARGIN <= margin < .5, 'Invalid full-body image margin')
    return copy.deepcopy(value)


def point(p):
    c.require(isinstance(p,(tuple,list)) and len(p)==3 and all(c.finite_number(v) for v in p),'Invalid camera point')


def look_at(location,target):
    from box_stage import camera_matrix
    point(location);point(target)
    d=[b-a for a,b in zip(location,target)]
    c.require(math.sqrt(sum(x*x for x in d))>1e-6 and math.hypot(d[0],d[1])>1e-6,'Singular camera direction/up')
    return [list(r) for r in camera_matrix({'location_m':location,'target_m':target})]


def pose_knots(trajectory):
    """Decode historical fixed-target paths into the same location/target knot model."""
    if trajectory['schema'] == 'dancemotion.fixed_target_quintic_translation.v1':
        return [{**k, 'target_m':trajectory['target_m']} for k in trajectory['knots']]
    c.require(trajectory['schema'] == 'dancemotion.look_at_pose_knots.v1', 'Unsupported pose path')
    return trajectory['knots']


def pose_at(trajectory,t):
    c.require(c.finite_number(t),'Invalid camera sample time')
    ks=pose_knots(trajectory)
    if len(ks)==1:return list(ks[0]['location_m']), list(ks[0]['target_m'])
    c.require(ks[0]['time_seconds']<=t<=ks[-1]['time_seconds'],'Camera sample outside declared time interval')
    for a,b in zip(ks,ks[1:]):
        if a['time_seconds']<=t<=b['time_seconds']:
            u=(t-a['time_seconds'])/(b['time_seconds']-a['time_seconds'])
            s=u*u*u*(10+u*(-15+6*u))
            return tuple([x+(y-x)*s for x,y in zip(a[key],b[key])] for key in ('location_m','target_m'))
    raise ValueError('Missing camera segment')


def location_at(trajectory,t):
    return pose_at(trajectory,t)[0]


def ideal_signature(row,t):
    return {**copy.deepcopy(row['optics']), 'matrix_world':look_at(*pose_at(row['trajectory'],t))}


def framing_margin(bundle,name):
    """A requested full-body constraint is separate from measured camera-domain flags.

    Original fixed cameras and historical v1 camera experiments retain the same
    minimum margin. A v2 request names full-body constraints explicitly; other
    added cameras still get complete projection, pose and clearance audits.
    """
    r=bundle.get('camera_request')
    if name in c.CAMERAS or r is None or r['schema'] == SCHEMA:return MIN_MARGIN
    return r['framing_requirements'].get(name)


def definitions(bundle):
    r=bundle.get('camera_request')
    return {} if r is None else {x['id']:x for x in r['added_cameras']}


def order(bundle):
    r=bundle.get('camera_request')
    return list(c.CAMERAS) if r is None else list(r['camera_order'])


def planned_signature(bundle,frame,name):
    d=definitions(bundle)
    if name in d:return ideal_signature(d[name],frame['time_seconds'])
    c.require(name in c.CAMERAS,'Unknown declared camera')
    return copy.deepcopy(bundle['report']['fixed_cameras'][name])


def spec_at(bundle,frame,name):
    d=definitions(bundle)
    if name in d:
        row=d[name];o=row['optics']
        location,target=pose_at(row['trajectory'],frame['time_seconds'])
        return {'id':name,'location_m':location,
                'target_m':target}, {'resolution':o['resolution'],'lens_mm':o['lens'],'sensor_width_mm':o['sensor_width']}
    rig=bundle['clip']['stage']['capture_rig']
    return next(x for x in rig['cameras'] if x['id']==name),rig


def check_signature(actual,planned):
    c.require(set(actual)==set(planned),'Missing sampled camera fields')
    for k,v in planned.items():
        if k not in ('matrix_world','clip'):
            c.require(actual[k]==v,'Camera optics changed: '+k)
    c.calibration(actual)
    for k in ('matrix_world','clip'):
        aa=[x for row in actual[k] for x in row] if k=='matrix_world' else actual[k]
        bb=[x for row in planned[k] for x in row] if k=='matrix_world' else planned[k]
        c.require(len(aa)==len(bb) and all(c.finite_number(a) and abs(a-b)<=POSE_TOLERANCE for a,b in zip(aa,bb)),
                  'Camera differs from declared pose/clip: '+k)


def camera_at(manifest,frame,name):
    if manifest.get('schema')==CAPTURE_SCHEMA:
        return manifest['camera_samples'][str(frame)][name]
    return manifest['cameras'][name]


def validate_samples(manifest,bundle):
    r=bundle.get('camera_request')
    if r is None:
        c.require('camera_samples' not in manifest and 'camera_request' not in manifest,'Undeclared camera trajectory')
        return
    c.require(manifest.get('camera_request')==r and manifest.get('camera_request_file')==bundle['camera_request_file'],
              'Camera request differs or missing')
    c.require('cameras' not in manifest,'Time-varying camera cannot masquerade as a fixed calibration')
    rows=manifest.get('camera_samples',{})
    c.require(set(rows)=={str(f['frame']) for f in bundle['selected']},'Missing/extra camera sample')
    for f in bundle['selected']:
        c.require(set(rows[str(f['frame'])])==set(order(bundle)),'Camera sample inventory mismatch')
        for name,cal in rows[str(f['frame'])].items():
            check_signature(cal['native_signature'],planned_signature(bundle,f,name))
            c.require(cal==c.calibration(cal['native_signature']),'Derived calibration differs from native sample')


def sampled_clearance(bundle,frames):
    """Conservative per-saved-sample geometry checks, not swept-camera certification."""
    from box_stage import surface_box,box_corners,project
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    from inspection_scene import evaluate_pose
    rig=make_dancer();caps=body_capsules(rig); w,d,h=bundle['clip']['stage']['room']['interior_m']
    margin=1.;clearance=float('inf');checks=0
    for f in frames:
        boxes=[]
        for p in f['people']:
            xyz,surface=evaluate_pose(rig,caps,p);boxes.append(surface_box(xyz,surface,caps))
        for name in order(bundle):
            cs,opt=spec_at(bundle,f,name);pos=cs['location_m']
            room_gap=min(w/2-abs(pos[0]),d/2-abs(pos[1]),pos[2],h-pos[2])
            clearance=min(clearance,room_gap)
            c.require(room_gap>=MIN_CLEARANCE_M,'Camera too close to room surface')
            cal=c.calibration(planned_signature(bundle,f,name));near,far=cal['native_signature']['clip'];W,H=opt['resolution']
            for lo,hi in boxes:
                gap=math.sqrt(sum(max(lo[i]-pos[i],0.,pos[i]-hi[i])**2 for i in range(3)))
                clearance=min(clearance,gap);c.require(gap>=MIN_CLEARANCE_M,'Camera intersects/approaches dancer bounds')
                for pt in box_corners((lo,hi)):
                    px,py,z=project(pt,cs,opt);m=min(px/W,1-px/W,py/H,1-py/H)
                    margin=min(margin,m);checks+=1
                    required=framing_margin(bundle,name)
                    if required is not None:
                        c.require(m>=required and near<z<far,'Camera trajectory loses declared body framing')
    return {'samples':len(frames),'box_corner_checks':checks,'minimum_normalized_margin':margin,
            'minimum_camera_center_clearance_m':clearance,'scope':'saved sample camera centers and conservative actor bounds only'}


def original_snapshot(bpy,scene,size,bundle):
    from lighting_study import nonlighting_snapshot
    added=set(definitions(bundle))
    return nonlighting_snapshot(bpy,scene,size,object_names=[o.name for o in scene.objects if o.name not in added])


def prepare_native(bpy,bundle,size):
    """Declare additions once; verify original scene at every planned recorded sample."""
    from inspection_scene import signature
    from capture_lighting import material_snapshot
    from stage_scene import verify_lighting
    from capture import audit_sample, native_pixels
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    from inspection_scene import rebind_actors
    r=bundle['camera_request'];root=bundle['root'];base=c.strict_json(c.safe_path(root,r['baseline_annotations']).read_bytes())
    scene=bpy.context.scene;original_names=sorted(o.name for o in scene.objects)
    c.require(not set(definitions(bundle))&set(original_names),'Added camera name occupied')
    frames=[bundle['clip']['frames'][f['source_sample_index']] for f in base['frames']]
    sampled_clearance(bundle,frames)
    rig=make_dancer();caps=body_capsules(rig);actors=rebind_actors(bpy,bundle['plan']['ids'],caps)
    baseline={im['source_frame']:im['native_witness']['scene_snapshot_before'] for im in base['images']}
    before={}
    for f in frames:
        scene.frame_set(f['frame'],subframe=0.);bpy.context.view_layer.update()
        snap=original_snapshot(bpy,scene,size,bundle)
        c.require(snap['sha256']==baseline[f['frame']],'Source scene differs from accepted fixed RGB at frame '+str(f['frame']))
        before[f['frame']]=(snap,material_snapshot(scene))
    for name,row in definitions(bundle).items():
        data=bpy.data.cameras.new(name);obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj)
        o=row['optics'];data.type=o['type'];data.lens=o['lens'];data.sensor_fit=o['sensor_fit']
        data.sensor_width=o['sensor_width'];data.sensor_height=o['sensor_height'];data.ortho_scale=o['ortho_scale']
        data.shift_x,data.shift_y=o['shift'];data.clip_start,data.clip_end=o['clip'];data.dof.use_dof=False
        obj['purpose']='declared_recording_camera'
    records=[]
    for i,f in enumerate(frames):
        audit=audit_sample(bpy,bundle,f,actors,rig,caps)
        samples=sample_native(bpy,bundle,f,size)
        c.require(sorted(o.name for o in scene.objects)==sorted(original_names+list(definitions(bundle))),'Native object inventory changed')
        after=original_snapshot(bpy,scene,size,bundle)
        c.require(after==before[f['frame']][0] and material_snapshot(scene)==before[f['frame']][1],
                  'Adding/sampling cameras changed original scene or materials')
        verify_lighting(bpy,scene,bundle['clip']['stage']['lighting'])
        truth=c.frame_truth(f,bundle['clip']['fps'])
        for name,cal in samples.items(): native_pixels(bpy,scene,scene.objects[name],truth,cal)
        records.append({'source_frame':f['frame'],'time_seconds':f['time_seconds'],'original_snapshot':after,
                        'materials':before[f['frame']][1],'sampled_cameras':samples,'geometry':audit['geometry']})
        if i in (0,len(frames)-1) or (i+1)%5==0:
            print(f'CAPTURE_CAMERA_PATH_CHECK {i+1}/{len(frames)} source_frame={f["frame"]}',flush=True)
    return {'schema':'dancemotion.camera_addition_native.v1','original_object_names':original_names,
            'added_camera_names':list(definitions(bundle)),'samples':records,'native_scene_saved':False}


def sample_native(bpy,bundle,frame,size):
    from inspection_scene import signature
    from mathutils import Matrix
    scene=bpy.context.scene
    c.require(scene.frame_current==frame['frame'] and scene.frame_subframe==0.,'Camera time differs from body time')
    for name in definitions(bundle):
        obj=scene.objects[name]
        c.require(not obj.animation_data and not obj.data.animation_data and not obj.constraints and not obj.parent,
                  'Undeclared native camera animation/parent/constraint')
        obj.matrix_world=Matrix(planned_signature(bundle,frame,name)['matrix_world'])
    bpy.context.view_layer.update()
    result={}
    for name in order(bundle):
        obj=scene.objects[name];c.require(not obj.data.dof.use_dof,'Undeclared depth of field')
        sig=signature(obj,size);check_signature(sig,planned_signature(bundle,frame,name))
        result[name]=c.calibration(sig)
    return result


def verify_native(manifest,bundle):
    r=bundle.get('camera_request')
    if r is None:
        c.require('camera_addition' not in manifest['native_checks'],'Undeclared added camera evidence');return
    root=bundle['root'];base=c.strict_json(c.safe_path(root,r['baseline_annotations']).read_bytes())
    audit=manifest['native_checks'].get('camera_addition',{})
    c.require(audit.get('schema')=='dancemotion.camera_addition_native.v1' and audit.get('native_scene_saved') is False,'Missing camera invariance audit')
    c.require(audit.get('added_camera_names')==list(definitions(bundle)),'Wrong added camera inventory')
    names=audit.get('original_object_names',[])
    c.require(isinstance(names,list) and len(names)==len(set(names)) and set(c.CAMERAS)|{'inspection_camera'}<=set(names)
              and not set(names)&set(definitions(bundle)),'Invalid original object inventory')
    # Recheck framing constraints independently of whether joints happen to fit.
    sampled_clearance(bundle, [bundle['clip']['frames'][f['source_sample_index']] for f in base['frames']])
    records=audit.get('samples',[])
    c.require([x['source_frame'] for x in records]==base['selected_source_frames'],'Incomplete trajectory native sample audit')
    refs={im['source_frame']:im['native_witness']['scene_snapshot_before'] for im in base['images']}
    lookup={}
    for row,f in zip(records,base['frames']):
        c.require(row['time_seconds']==f['time_seconds'],'Native camera clock changed')
        snap=row['original_snapshot']
        c.require(snap['frame']==f['source_frame'] and snap['subframe']==0. and snap['sha256']==refs[f['source_frame']],
                  'Original evaluated scene does not match accepted fixed images')
        c.require(snap['objects']==len(names)-len(bundle['clip']['stage']['lighting']['positions_m']), 'Incomplete original inventory snapshot')
        c.require(set(snap['cameras'])==set(c.CAMERAS)|{'inspection_camera'},'Original camera inventory changed')
        for n in c.CAMERAS:c.require(snap['cameras'][n]==bundle['report']['fixed_cameras'][n],'Fixed camera changed')
        c.check_geometry_audit(row['geometry'],len(f['people']))
        c.require(set(row['sampled_cameras'])==set(order(bundle)),'Missing added camera sample')
        for name,cam in row['sampled_cameras'].items():
            check_signature(cam['native_signature'],planned_signature(bundle,{'time_seconds':f['time_seconds']},name))
            c.require(cam==c.calibration(cam['native_signature']),'Native trajectory calibration inconsistent')
        c.require(re.fullmatch('[0-9a-f]{64}',row['materials']['sha256']) and row['materials']['materials']>0,'Missing materials audit')
        lookup[f['source_frame']]=row
    c.require(len({r['materials']['sha256'] for r in records})==1,'Material settings changed across samples')
    for image in manifest['images']:
        row=lookup[image['source_frame']];w=image['native_witness']
        c.require(camera_at(manifest,image['source_frame'],image['camera_id'])==row['sampled_cameras'][image['camera_id']],
                  'Captured camera differs from audited trajectory sample')
        c.require(w.get('original_snapshot_before')==w.get('original_snapshot_after')==row['original_snapshot'],
                  'Original scene changed at render')
        c.require(w.get('materials_before')==w.get('materials_after')==row['materials'],'Materials changed at render')
    c.require(manifest['render_settings']==base['render_settings'],'Moving camera changed exposure or render profile')
