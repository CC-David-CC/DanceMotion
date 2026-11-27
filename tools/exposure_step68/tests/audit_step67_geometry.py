#!/usr/bin/env python3
"""Read-only audit of genuine Step67 returned recording/camera artifacts.

This runs pure source reconstruction, FK/projection, identity and returned-witness
checks. It does not call bind_inputs/verify_annotations, create a .blend, import a
native engine, simulate or render. Native scene readback claims remain reported.
"""
from __future__ import annotations
import copy
import gzip
import hashlib
import importlib
import itertools
import json
import math
from pathlib import Path
import re
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
ROOT = WS / 'work/step67_return'
CODE = WS / 'work/step67_test_project'
ZIP = WS / 'upload/motion_step67_return.zip'
FIXED = ['room_NE', 'room_NW', 'room_SW', 'room_SE']
MOVING = 'camera_sweep_001'
FRAMES = {'synchronous': [1,251,351,551,901,1401], 'cross_phase':[1,351,412,551,901,1401]}
EXPECTED_ZIP = 'df78b6cfb78274211094a808140007e4072d52732d39f71899df7073dddb8e53'
EXPECTED_PLAN = 'fe64f6d017fe877fba910c0db39a79437c8f8f16e93de0c075f17f31fcc64f88'


def req(ok, message):
    if not ok: raise ValueError(message)


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path): return json.loads(path.read_bytes())


class RefuseNative:
    def find_spec(self, name, *args):
        if name in ('bpy','mujoco') or name.startswith(('bpy.','mujoco.')):
            raise AssertionError('Native engines are outside this returned-artifact audit')


def bounds(xyz, surface, capsules):
    lo=np.full(3,np.inf); hi=np.full(3,-np.inf)
    for capsule in capsules:
        for name in (capsule.start,capsule.end):
            p=np.asarray(xyz[name],dtype=float)
            lo=np.minimum(lo,p-capsule.radius); hi=np.maximum(hi,p+capsule.radius)
    for shoe in surface['shoes'].values():
        v=np.asarray(shoe['vertices'],dtype=float)
        lo=np.minimum(lo,v.min(axis=0));hi=np.maximum(hi,v.max(axis=0))
    return lo,hi


def project(points, sig):
    inv=np.linalg.inv(np.asarray(sig['matrix_world'],dtype=float))
    p=np.asarray(points)@inv[:3,:3].T+inv[:3,3]
    z=-p[:,2];req(np.all(z>0),'Point behind camera')
    w,h=sig['resolution'];f=w*sig['lens']/sig['sensor_width']
    return np.column_stack((w/2+f*p[:,0]/z,h/2-f*p[:,1]/z)),z


def main():
    start=time.perf_counter();sys.dont_write_bytecode=True
    sys.meta_path.insert(0,RefuseNative())
    output=HERE/'geometry_audit.json';req(not output.exists(),'Audit output is create-only')
    req(sha(ZIP)==EXPECTED_ZIP,'Unexpected return ZIP')
    manifest=read(ROOT/'data/motion_step67/report.json')
    plan=read(ROOT/'data/motion_step67/plan.json')
    frozen_plan=WS/'work/step67_motion_validation/actual_source_plan.json'
    req(sha(frozen_plan)==EXPECTED_PLAN and plan==read(frozen_plan),'Returned decoded plan differs from frozen actual-source plan')
    req(not list(ROOT.rglob('*.blend')),'Scope must be reconsidered if native scene files are provided')
    watched={p:sha(p) for p in ROOT.rglob('*') if p.is_file()}
    source_pins={**manifest['checkpoint_sha256'],**manifest['scientific_source_sha256']}
    staged_pins={}
    for rel,digest in source_pins.items():
        path=CODE/rel
        if path.is_file():
            req(sha(path)==digest,'Staged scientific input differs: '+rel);staged_pins[rel]=digest;watched[path]=digest
    for folder in reversed([CODE/'src', CODE/'tools/capture_step40',CODE/'tools/crowd_step65',CODE/'tools/observations_step55']):
        sys.path.insert(0,str(folder))
    import recorded_motion as recorded
    import capture_core as core
    import capture_cameras as cameras
    import capture_schedule as schedules
    import capture_lighting as lights
    import box_stage as stage
    import dm65_catalog as catalog
    import dm55_io,dm55_adapter
    from inspection_scene import evaluate_pose
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    rig=make_dancer();capsules=body_capsules(rig)
    modules={'capture_core':core,'capture_cameras':cameras,'dm55_io':dm55_io,'dm55_adapter':dm55_adapter}
    prior=read(CODE/'data/physics_step52_inspection_report.json')
    result={'schema':'dancemotion.step67.return_geometry_audit.v1','scope':__doc__,
            'archive':{'path':str(ZIP.relative_to(WS)),'sha256':EXPECTED_ZIP,'bytes':ZIP.stat().st_size},
            'frozen_preflight_plan_sha256':EXPECTED_PLAN,'returned_plan_sha256':sha(ROOT/'data/motion_step67/plan.json'),
            'returned_decoded_plan_exactly_matches_frozen_plan':True,
            'native_engine_executed':False,'native_scene_files_available':False,
            'full_native_verifier_executed':False,'simulation_steps_performed':0,'renders_performed':0,
            'visual_review_performed':False,'cases':{}}
    count_images=count_proj=count_targets=count_states=count_box=0
    for case in plan['cases']:
        name=case['name'];p=case['paths'];selected=FRAMES[name]
        clip=read(ROOT/p['source']);receipt=read(ROOT/p['import']);inspection=read(ROOT/p['inspection'])
        req(case['selected_source_frames']==selected,'Frozen frame selection changed')
        req(receipt['scene_sha256']==inspection['source_sha256']==sha(ROOT/p['source']),'Source clip hash binding failed')
        req(inspection['blend_file']==p['blend'] and inspection['blend_sha256']==next(c['native_scene_sha256']for c in manifest['cases']if c['name']==name),'Reported scene hashes disagree')
        req(inspection['fixed_cameras']==prior['fixed_cameras'],'Fixed room cameras differ from accepted original')
        for rel,digest in receipt['input_sha256'].items():
            req((CODE/rel).is_file() and sha(CODE/rel)==digest,'Source compiler input mismatch: '+rel)
            if (ROOT/rel).is_file():req(sha(ROOT/rel)==digest,'Returned compiler input mismatch: '+rel)
        rebuilt,base_receipt=recorded.compile_instances(CODE,read(ROOT/p['request']))
        req(rebuilt==clip,'Recompiled source differs from returned clip')
        for k,v in base_receipt.items():req(receipt[k]==v,'Recompiled receipt differs: '+k)
        req(inspection['recorded_motion']==base_receipt,'Inspection recording receipt differs')
        canonical=ROOT/case['source_recording']['canonical_file']
        req(sha(canonical)==case['source_recording']['canonical_sha256'],'Canonical hash differs')
        rows=[json.loads(x)for x in gzip.decompress(canonical.read_bytes()).splitlines()]
        req(len(rows)==len(clip['frames'])==1401,'Source state count differs')
        for i,(row,f)in enumerate(zip(rows,clip['frames'])):
            req(f['frame']==i+1 and f['time_seconds']==row['time_seconds'],'Source index or timestamp changed')
            original=copy.deepcopy(row['person']);original['id']='dancer_001'
            req(f['people']==[original],'Source state changed beyond declared identity')
        count_states+=len(rows)
        selection=read(ROOT/p['selection'])
        req(selection==case['selection'],'Selection receipt differs')
        req([r['source_frame']for r in selection['selected_existing_frames']]==selected,'Selection inventory differs')
        for row in selection['selected_existing_frames']:
            i=row['source_frame']-1
            req(row['canonical_row_index_zero_based']==i and row['native_integration_index']==i*10
                and row['actual_native_time_s']==rows[i]['time_seconds'],'Measured selection clock changed')
        truth={f:core.frame_truth(clip['frames'][f-1],clip['fps'],recorded.annotation_provenance(clip))for f in selected}
        req([truth[f]['time_seconds']for f in selected]==case['selected_timestamps_seconds'],'Selected original times changed')
        actual_geometry=stage.measure_geometry(clip)
        req(actual_geometry==receipt['geometry_measurements']==case['full_source_geometry'],'All-state shared geometry differs')
        req(stage.analyze_clip(clip)==inspection['box_stage']['source_analysis'],'Recorded-source stage analysis differs')
        request=read(ROOT/p['camera_request'])
        req(request['added_cameras']==[case['moving_camera']] and request['camera_order']==[MOVING],'Prescribed moving camera differs')
        req(request['baseline_annotations_sha256']==sha(ROOT/request['baseline_annotations']),'Fixed baseline binding changed')
        bundles={};captures=[];capture_results={}
        for partition in ('fixed','moving'):
            rel=f"data/{p[partition+'_capture']}/annotations.json";ann=read(ROOT/rel)
            report=read(ROOT/f"data/{p[partition+'_capture']}/report.json")
            cams=FIXED if partition=='fixed' else [MOVING]
            schedule=read(ROOT/p[partition+'_schedule'])
            schedules.validate_request(schedule)
            expected_schedule=schedules.build_schedule([clip['frames'][f-1]for f in selected],100,None,camera_order=cams)
            req(ann['capture_schedule']==report['capture_schedule']==expected_schedule,'Capture schedule differs')
            req(schedule['source_frames']==selected and schedule['source_sha256']==sha(ROOT/p['source'])
                and schedule['camera_order']==cams and schedule['presentation_fps']is None,'Work request differs')
            bundle={'root':ROOT,'clip':clip,'report':inspection,'source_relative':p['source'],'report_relative':p['inspection'],
                    'selected':[clip['frames'][f-1]for f in selected],
                    'input_sha256':{p['inspection']:sha(ROOT/p['inspection'])},
                    'camera_request':None if partition=='fixed' else request,
                    'camera_request_file':None if partition=='fixed' else p['camera_request'],'capture_lighting':None}
            if partition=='moving':req(cameras.validate_request(request,bundle)==request,'Invalid camera request')
            cameras.validate_samples(ann,bundle);cameras.verify_native(ann,bundle);lights.verify_native(ann,bundle)
            bundles[partition]=bundle
            req(report['annotations_sha256']==sha(ROOT/rel),'Capture report annotation hash differs')
            req(ann['recording_instances']==recorded.annotation_provenance(clip),'Capture source attribution changed')
            req(ann['selected_source_frames']==selected and ann['camera_order']==cams and ann['joint_names']==rig.order,'Capture inventory differs')
            req(ann['simulation_steps_performed']==0 and ann['animation_rebuilt']is False and ann['native_scene_saved']is False,'Capture scope changed')
            req(ann['source_manifest']==p['source'] and ann['inspection_report']==p['inspection'] and ann['blend_file']==p['blend'],'Capture provenance differs')
            req(ann['source_sample_count']==1401 and ann['source_fps']==100,'Capture source clock/count differs')
            checks=ann['native_checks'];room=checks['room']
            req(checks['blender_version']==inspection['blender_version'] and checks['readback_source_sha256']==inspection['source_sha256'] and checks['inputs_unchanged']is True,'Native witness source mismatch')
            req(room['status']=='BOX_STAGE_NATIVE_VERIFIED' and room['perspective_projection_checks']==6*4*32
                and room['room_surfaces_checked']==6 and room['room_lights_checked']==len(clip['stage']['lighting']['positions_m'])
                and room['projection_tolerance_px']==core.PROJECTION_TOLERANCE_PX
                and 0<=room['maximum_projection_error_px']<=core.PROJECTION_TOLERANCE_PX,'Native room witness incomplete')
            lights.verify_observation(room['lighting_check'],clip['stage']['lighting'])
            req([x['source_frame']for x in checks['frame_geometry']]==selected,'Native geometry witness inventory differs')
            for row in checks['frame_geometry']:core.check_geometry_audit(row['geometry'],1)
            req(report['native_geometry_audits']==checks['frame_geometry'],'Separate verifier geometry receipt differs')
            max_fk=0.
            for f,af in zip(selected,ann['frames']):
                core.verify_frame_truth(af,truth[f])
                for j,pt in af['people'][0]['joints_world_m'].items():max_fk=max(max_fk,math.dist(pt,truth[f]['people'][0]['joints_world_m'][j]))
            req(len(ann['frames'])==6,'Unexpected frame truth count')
            keys=[(f,c)for f in selected for c in cams]
            req([(x['source_frame'],x['camera_id'])for x in ann['images']]==keys,'Incomplete or duplicate image coverage')
            stats={'images':len(keys),'joint_projection_checks':0,'maximum_recomputed_world_joint_error_m':max_fk,
                   'maximum_recomputed_label_error_px':0.,'maximum_independent_projection_error_px':0.,
                   'maximum_returned_native_projection_error_px':0.,'maximum_ideal_camera_projection_error_px':0.,
                   'maximum_camera_pose_component_error':0.,'png_bytes':0,'png_crc_pixel_stream_and_digests_verified':True}
            snap={};witness_error=None
            for image in ann['images']:
                f=image['source_frame'];camera=image['camera_id'];cal=cameras.camera_at(ann,f,camera)
                req(cal==core.calibration(cal['native_signature']),'Calibration inconsistent')
                planned=cameras.planned_signature(bundle,truth[f],camera)
                cameras.check_signature(cal['native_signature'],planned)
                stats['maximum_camera_pose_component_error']=max(stats['maximum_camera_pose_component_error'],float(np.max(abs(np.asarray(cal['native_signature']['matrix_world'])-np.asarray(planned['matrix_world'])))))
                expected=core.expected_image_people(truth[f],cal);core.verify_image_people(image['people'],expected)
                witness=image['native_witness']
                req(image['time_seconds']==truth[f]['time_seconds']and witness['active_camera']==camera and witness['source_frame']==f and witness['frame_subframe']==0.,'Image time/frame/camera witness changed')
                req(witness['camera_signature']==cal['native_signature'],'Native signature differs')
                req(image['path']==core.image_relative(p[partition+'_capture'],camera,f,camera_order=cams),'Image path does not bind frame/camera')
                info=core.png_info(ROOT/image['path'],cal['native_signature']['resolution']);req(info==image['file'],'PNG differs')
                stats['png_bytes']+=info['bytes']
                h=witness['scene_snapshot_before'];req(re.fullmatch('[0-9a-f]{64}',h)and witness['scene_snapshot_after']==h,'Scene witness differs before/after')
                req(f not in snap or snap[f]==h,'Views do not share returned scene snapshot');snap[f]=h
                native=witness['projected_joint_pixels'];req(set(native)=={'dancer_001'}and set(native['dancer_001'])==set(rig.order),'Native projection inventory differs')
                world=truth[f]['people'][0]['joints_world_m'];pixels,_=project([world[j]for j in rig.order],cal['native_signature'])
                spec,optics=cameras.spec_at(bundle,truth[f],camera)
                for i,j in enumerate(rig.order):
                    value=image['people'][0]['joints'][j];computed=expected[0]['joints'][j]
                    stats['maximum_recomputed_label_error_px']=max(stats['maximum_recomputed_label_error_px'],math.dist(value['pixel_xy'],computed['pixel_xy']))
                    stats['maximum_independent_projection_error_px']=max(stats['maximum_independent_projection_error_px'],math.dist(value['pixel_xy'],pixels[i]))
                    error=math.dist(value['pixel_xy'],native['dancer_001'][j]);ideal=math.dist(value['pixel_xy'],stage.project(world[j],spec,optics)[:2])
                    req(error<=core.PROJECTION_TOLERANCE_PX and ideal<=core.PROJECTION_TOLERANCE_PX,'Returned native/ideal camera projection tolerance failed')
                    req(value['in_image']and value['within_clip'],'Joint projection out of bounds')
                    if error>stats['maximum_returned_native_projection_error_px']:
                        stats['maximum_returned_native_projection_error_px']=error
                        witness_error={'source_frame':f,'camera':camera,'joint':j}
                    stats['maximum_ideal_camera_projection_error_px']=max(stats['maximum_ideal_camera_projection_error_px'],ideal)
                    stats['joint_projection_checks']+=1
            req(stats['maximum_returned_native_projection_error_px']==report['maximum_native_projection_error_px']
                and stats['maximum_ideal_camera_projection_error_px']==report['maximum_ideal_rig_projection_error_px'],'Recomputed native summary differs from separate verifier report')
            req(stats['png_bytes']==report['image_bytes']and len(keys)==report['images']
                and stats['joint_projection_checks']==report['image_joint_projection_checks'],'Capture accounting differs')
            stats['maximum_native_error_witness']=witness_error
            stats['native_scene_snapshot_witnesses_checked']=len(snap)
            stats['source_sha256']=sha(ROOT/rel)
            capture_results[partition]=stats;captures.append({'annotation_path':rel,'annotations':ann})
            count_images+=len(keys);count_proj+=stats['joint_projection_checks']
        joined=catalog.identity_rows(clip,captures,modules)
        identity={'episode_id':joined['episode_id'],'session_id':joined['session_id'],'lineage_tokens':joined['lineage_tokens'],
                  'split_assignment':'unassigned','camera_ids':joined['camera_ids'],
                  'frames':[{'source_frame':f['truth']['source_frame'],'exact_time_seconds':f['truth']['time_seconds'],'world_id':f['world_id'],
                             'views':[{k:v[k]for k in ('camera_id','observation_id','annotation_path','image_index')}for v in f['views']]}for f in joined['frames']],
                  'scope':'Artifact identity and exact-time correspondence; no learned association, visibility measurement, or training split.'}
        req(identity==read(ROOT/f'data/motion_step67/{name}_capture_identity.json'),'Five-view identity receipt differs')
        req(joined['lineage_tokens']==case['lineage_tokens']and joined['camera_ids']==sorted(FIXED+[MOVING]),'Lineage or camera identities differ')
        req(len(joined['frames'])==6 and all(len(f['views'])==5 for f in joined['frames']),'Missing five-view state')
        count_targets+=6*32
        moving_bound=cameras.sampled_clearance(bundles['moving'],clip['frames'])
        req(moving_bound==case['moving_camera_path_geometry'],'All-state prescribed camera clearance differs')
        # Independent vectorized inverse-matrix projection of conservative surface bounds.
        cams={c:{'minimum_normalized_margin':1.,'minimum_depth_m':float('inf'),'maximum_depth_m':0.,
                 'minimum_room_clearance_m':float('inf'),'minimum_body_box_clearance_m':float('inf'),'box_corners':0}for c in FIXED+[MOVING]}
        max_bounds=0.
        for frame in clip['frames']:
            xyz,surface=evaluate_pose(rig,capsules,frame['people'][0]);lo,hi=bounds(xyz,surface,capsules)
            a,b=stage.surface_box(xyz,surface,capsules);max_bounds=max(max_bounds,float(np.max(abs(lo-a))),float(np.max(abs(hi-b))))
            corners=np.asarray(list(itertools.product(*zip(lo,hi))))
            for c,stats in cams.items():
                sig=cameras.planned_signature(bundles['moving'],frame,c)
                pixels,z=project(corners,sig);w,h=sig['resolution'];margin=float(np.min(np.minimum.reduce((pixels[:,0]/w,1-pixels[:,0]/w,pixels[:,1]/h,1-pixels[:,1]/h))))
                near,far=sig['clip'];req(margin>(.03 if c==MOVING else .05) and np.min(z)>near and np.max(z)<far,'Full-body saved-state framing failed')
                if margin<stats['minimum_normalized_margin']:
                    stats['minimum_normalized_margin']=margin;stats['margin_witness']={'source_frame':frame['frame'],'native_time_s':frame['time_seconds']}
                stats['minimum_depth_m']=min(stats['minimum_depth_m'],float(np.min(z)));stats['maximum_depth_m']=max(stats['maximum_depth_m'],float(np.max(z)))
                location=np.asarray(sig['matrix_world'])[:3,3];rw,rd,rh=clip['stage']['room']['interior_m']
                rg=float(min(rw/2-abs(location[0]),rd/2-abs(location[1]),location[2],rh-location[2]));bg=float(np.linalg.norm(np.maximum.reduce((lo-location,np.zeros(3),location-hi))))
                req(min(rg,bg)>=.2,'Camera/body-room clearance failed')
                stats['minimum_room_clearance_m']=min(stats['minimum_room_clearance_m'],rg);stats['minimum_body_box_clearance_m']=min(stats['minimum_body_box_clearance_m'],bg)
                stats['box_corners']+=8;count_box+=8
        req(max_bounds==0,'Independent full body bounds differ')
        ng=inspection['geometry_audit'];counts=core.geometry_counts()
        req(all(ng[k]==n*1401 for k,n in counts.items()),'Reported full native readback counts differ')
        req(all(0<=v<=core.GEOMETRY_TOLERANCE_M for k,v in ng.items()if k.startswith('max_')),'Reported native readback geometry beyond tolerance')
        req(inspection['person_states_checked']==1401 and inspection['fixed_camera_sample_checks']==4*1401
            and inspection['verified_after_native_file_reopen']is True,'Reported native readback inventory differs')
        result['cases'][name]={'trial':case['trial'],'canonical_sha256':sha(canonical),'compiled_clip_sha256':sha(ROOT/p['source']),
            'reconstructed_source_states':1401,'source_pose_and_time_exact':True,'unchanged_source_body_model':True,
            'selected_source_frames':selected,'selected_native_timestamps_seconds':[truth[f]['time_seconds']for f in selected],
            'fixed_calibrations_exactly_match_prior_native_reference':True,'captures':capture_results,
            'five_view_identity_rows_recomputed':6,'five_view_original_world_truth_identical':True,'joint_targets':192,
            'lineage_tokens':joined['lineage_tokens'],'split_assignment':'unassigned','all_saved_state_camera_bounds':cams,
            'maximum_independent_surface_bounds_discrepancy_m':max_bounds,'shared_geometry_recomputed':actual_geometry,
            'shared_moving_camera_path_recomputed':moving_bound,
            'reported_only_native_readback':{'blender_version':inspection['blender_version'],'source_samples':inspection['source_samples'],
                'person_states_checked':inspection['person_states_checked'],'geometry_audit':ng,
                'full_sequence_native_projection_checks':inspection['box_stage']['native_checks']['perspective_projection_checks'],
                'maximum_full_sequence_native_projection_error_px':inspection['box_stage']['native_checks']['maximum_projection_error_px'],
                'blend_file':inspection['blend_file'],'blend_sha256':inspection['blend_sha256']}}
        print('STEP67_RETURN_CASE_GEOMETRY_AUDITED',name,flush=True)
    req((count_images,count_proj,count_targets,count_states,count_box)==(60,1920,384,2802,112080),'Audit totals differ')
    imported={}
    for mod in tuple(sys.modules.values()):
        path=getattr(mod,'__file__',None)
        if path and Path(path).resolve().is_relative_to(CODE):
            path=Path(path).resolve();rel=str(path.relative_to(CODE));digest=sha(path)
            req(rel in staged_pins and digest==staged_pins[rel],'Imported source is not pinned by returned report: '+rel)
            imported[rel]=digest
    req(all(sha(p)==h for p,h in watched.items()),'Read-only audit input mutation detected')
    result.update({'status':'STEP67_RETURN_PURE_GEOMETRY_AND_WITNESS_CONSISTENCY_VERIFIED',
        'images_checked':count_images,'image_joint_projections_recomputed':count_proj,'unique_timestamped_joint_targets':count_targets,
        'original_source_states_reconstructed':count_states,'conservative_box_corner_projection_checks':count_box,
        'imported_scientific_sources_sha256':imported,'return_files_unchanged':True,'staged_input_files_unchanged':True,
        'reported_visual_review':manifest['visual_review'],'training_data_approved':False,'split_assignment':'unassigned',
        'elapsed_seconds':time.perf_counter()-start,'script_sha256':sha(Path(__file__)),
        'limitations':[
            'No .blend supplied; full native animation/reopen/object geometry verification cannot be rerun here.',
            'Native pixel coordinates, snapshots and material hashes are returned witnesses checked for consistency, not newly measured native values.',
            'All-state moving-camera bounds use the prescribed path at the 1,401 saved times; native camera poses exist for six selected times only.',
            'Body bounding boxes are conservative surface envelopes; saved-state containment does not prove unsaved-time containment or anatomical visibility.',
            'PNG checks bind genuine returned files and validate CRC/pixel streams; they do not visually review RGB or infer landmarks.',
            'No model training, pose detector, association, tracking, real-camera measurement, split promotion, retiming or new simulation performed.'
        ]})
    with output.open('x')as s:json.dump(result,s,indent=2,sort_keys=True,allow_nan=False);s.write('\n')
    print(result['status'],json.dumps({'images':count_images,'projections':count_proj,'states':count_states,'seconds':result['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
