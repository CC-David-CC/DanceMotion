"""Constructed ten-actor geometry / actual-source API integration, never native.

At one original timestamp, repeat the two returned Step64 component meshes at
the accepted ten-instance offsets. This deliberately does not claim a fresh
Blender tessellation, render fingerprint, pixel match, or .blend qualification.
"""
from __future__ import annotations
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
WORK=HERE.parent
PROJECT=WORK/'step65_test_project'
PACKAGE=WORK/'step65_package'
sys.path.insert(0,str(PACKAGE))
import dm65_common as common
import dm65_catalog as adapter
import dm65_verify as verifier


def main():
    start=time.monotonic()
    modules=common.bind_modules(PROJECT)
    source=common.read(PROJECT,common.SOURCE)
    report=common.read(PROJECT,common.INSPECTION)
    d=common.design()
    core=modules['capture_core'];g=modules['dm54_geometry'];measure=modules['dm59_measure']
    provenance=modules['recorded_motion'].annotation_provenance(source)
    truths=[core.frame_truth(source['frames'][f-1],100,provenance) for f in common.FRAMES]
    joint_names=list(truths[0]['people'][0]['joints_world_m'])
    captures=[]
    for label,names in [('fixed',list(common.FIXED)),('moving',[common.CAMERA])]:
        ann={'schema':core.SCHEMA if label=='fixed' else modules['capture_cameras'].CAPTURE_SCHEMA,
             'fixture_origin':'constructed_metadata_no_RGB_or_native_capture',
             'source_manifest':common.SOURCE,'source_fps':100,'joint_names':joint_names,
             'recording_instances':provenance,'selected_source_frames':list(common.FRAMES),
             'camera_order':names,'frames':copy.deepcopy(truths),'images':[],
             'render_settings':{'fixture_origin':'constructed_metadata_only','resolution':[1280,720]}}
        if label=='fixed':
            ann['cameras']={name:core.calibration(report['fixed_cameras'][name]) for name in names}
        else:
            ann['camera_samples']={str(t['source_frame']):{common.CAMERA:core.calibration(
                modules['capture_cameras'].ideal_signature(d['moving_camera'],t['time_seconds']))} for t in truths}
        for truth in truths:
            for name in names:
                cal=modules['capture_cameras'].camera_at(ann,truth['source_frame'],name)
                token=f"constructed_metadata_only:{truth['source_frame']}:{name}".encode()
                ann['images'].append({'source_frame':truth['source_frame'],'time_seconds':truth['time_seconds'],
                    'camera_id':name,'path':f"renders/constructed/{name}_{truth['source_frame']:06d}.png",
                    'file':{'width':1280,'height':720,'sha256':hashlib.sha256(token).hexdigest()},
                    'people':core.expected_image_people(truth,cal)})
        captures.append({'annotation_path':f'data/constructed_{label}/annotations.json','annotations':ann})
    joined=adapter.identity_rows(source,captures,modules)
    frame=joined['frames'][0]
    assert frame['truth']['source_frame']==701
    old=json.loads(gzip.decompress((PROJECT/'data/attribution_step64/meshes_000701.json.gz').read_bytes()))
    capsules=modules['surface_geometry'].body_capsules(modules['kinematics'].make_dancer())
    registry=g.registry_for(d['actor_ids'],capsules,source['stage'])
    objects=[copy.deepcopy(o) for o in old['objects'] if not o['metadata']['name'].startswith('dancer_')]
    for item in d['instances']['instances']:
        is_left=item['trial']=='whole_left_1000hz'
        prefix='dancer_001' if is_left else 'dancer_002'
        base=[0.,-1.2] if is_left else [0.,1.2]
        delta=[item['translation_xy_m'][i]-base[i] for i in range(2)]
        for old_object in old['objects']:
            if not old_object['metadata']['name'].startswith(prefix+'.'):continue
            obj=copy.deepcopy(old_object)
            obj['metadata']['name']=item['id']+obj['metadata']['name'][len(prefix):]
            for axis in range(2):obj['metadata']['matrix_world'][axis][3]+=delta[axis]
            objects.append(obj)
    evidence={'schema':old['schema'],'source_frame':701,'subframe':0.,'registry':registry,
              'objects':sorted(objects,key=lambda x:x['metadata']['name'])}
    geometry=g.world_geometry(evidence,registry)
    full_plan=measure.surface_plan(evidence,registry)
    assert len(full_plan['samples'])==4140
    assert {p['owner_id'] for p in full_plan['samples'].values()}==set(d['actor_ids'])
    reduced_plan=copy.deepcopy(full_plan)
    selected=[]
    for actor in d['actor_ids']:
        selected.extend(sorted(sid for sid,p in full_plan['samples'].items() if p['owner_id']==actor)[:2])
    reduced_plan['samples']={sid:full_plan['samples'][sid] for sid in sorted(selected)}
    moving=next(v for v in frame['views'] if v['camera_id']==common.CAMERA)
    print('CONSTRUCTED_INTEGRATION actual_source=701 geometry_derived_from_returned_two_templates actors=10 full_material_plan=4140 selected_material_points=20',flush=True)
    domain=modules['dm62_domain'].measure_domain(geometry,moving['camera'])
    assert set(domain['actors'])==set(d['actor_ids'])
    assert domain['relation']=='partial'
    assert domain['actors']['dancer_007']['relation']=='outside'
    print('CONSTRUCTED_INTEGRATION triangle_domain_complete actors=10 relation=partial',flush=True)
    measured=measure.measure_frame(frame,frame['views'],evidence,reduced_plan,modules,progress=True)
    joints,surfaces=verifier.record_counts(frame,measured,reduced_plan,measure.STATES)
    assert sum(joints.values())==1600 and sum(surfaces.values())==100
    actual=measured['views'][moving['id']]
    outside_queries=[q for q in actual['joint_queries'] if q['person_id']=='dancer_007']
    assert len(outside_queries)==32 and all(q['surface']['classification']=='outside_camera_domain' for q in outside_queries)
    assert all(q['recording_sample']==next(p['recording_sample'] for p in frame['truth']['people'] if p['id']==q['person_id'])
               for v in measured['views'].values() for q in v['joint_queries'])
    assert len(frame['truth']['people'])==10 and sum(len(p['joints_world_m']) for p in frame['truth']['people'])==320
    adversarial=[]
    for name,mutate in [
        ('wrong_world',lambda value:value.__setitem__('world_sample_id','world_foreign')),
        ('wrong_observation',lambda value:next(iter(value['views'].values())).__setitem__('observation_id','obs_foreign')),
        ('duplicate_joint',lambda value:next(iter(value['views'].values()))['joint_queries'].__setitem__(1,copy.deepcopy(next(iter(value['views'].values()))['joint_queries'][0]))),
        ('missing_hidden_material_point',lambda value:next(iter(value['views'].values()))['surface_samples'].pop(selected[-1])),
    ]:
        bad=copy.deepcopy(measured);mutate(bad)
        try:verifier.record_counts(frame,bad,reduced_plan,measure.STATES)
        except ValueError as error:adversarial.append({'case':name,'rejected':True,'message':str(error)})
        else:raise AssertionError('Adversarial record accepted: '+name)
    # The final shared evidence comparison must also reject a plausible-looking
    # but false attribution, even when its aggregate inventory is unchanged.
    bad=copy.deepcopy(measured)
    q=next(iter(bad['views'].values()))['joint_queries'][0]
    q['recording_sample']['recording_id']='recording_foreign'
    try:g.close_records(bad,measured)
    except ValueError as error:adversarial.append({'case':'source_recording_substitution','rejected':True,'message':str(error)})
    else:raise AssertionError('Source recording substitution accepted')
    result={'schema':'dancemotion.step65.constructed_api_integration.v1','status':'CONSTRUCTED_BOUNDED_API_INTEGRATION_PASSED',
        'fixture_origin':'Constructed by copying returned frame701 dancer001/002 component meshes to accepted ten-instance offsets. No new native transforms/tessellation or RGB. Moving calibration is planned ideal, not native readback.',
        'native_execution_performed':False,'blend_file_created':False,'RGB_files_created':0,
        'source_frame':701,'actual_accepted_source_sha256':common.sha(PROJECT/common.SOURCE),
        'complete_actor_count':10,'complete_joint_target_count':320,'constructed_triangles':len(geometry['triangles']),
        'persistent_material_plan_count':4140,'bounded_selected_material_point_count':20,
        'joint_queries':sum(joints.values()),'surface_queries':sum(surfaces.values()),
        'joint_counts':dict(joints),'surface_counts':dict(surfaces),'moving_triangle_domain':domain,
        'adversarial_cases':adversarial,'elapsed_seconds':time.monotonic()-start,
        'not_established':['Fresh native capture','Actual ten-person native mesh equality','Full 103500 surface-query run','Physical or learned-observer evidence']}
    (HERE/'bounded_measurement_result.json').write_bytes(common.encoded(result))
    print(json.dumps({k:v for k,v in result.items() if k!='moving_triangle_domain'},indent=2))


if __name__=='__main__':main()
