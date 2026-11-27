"""Recheck every joint and material-point ray from complete stored evaluated meshes."""
from __future__ import annotations
import argparse, copy, itertools, math
from collections import Counter
from pathlib import Path
from dm59_common import *
from dm59_binding import inputs
from dm59_measure import *
from dm59_supervision import make_catalog,Supervisor


def make_plan(root):
    return {'schema':'dancemotion.step59.plan.v1','source':SOURCE,'source_frames':list(FRAMES),
            'images_reused':125,'camera_streams':5,'people':2,'joint_queries':8000,
            'truth':'full original pose retained, including hidden coordinates; not hallucinated data',
            'new_rgb_images':0,'physics_steps':0,'source_replacements':[],
            'semantics':SEMANTICS,'input_sha256':checkpoint(root)}


def check_controls(value):
    labels=['other_dancer_nearest','same_owner_different_primitive','excluded_joint_endpoint','out_of_image',
            'evaluated_shape_key_reveals_back','no_surface','near_plane_excludes_front']
    classes=['other_dancer','same_dancer','no_intersection','outside_camera_domain','same_dancer','no_intersection','no_intersection']
    require(value.get('status')=='NATIVE_SURFACE_CONTROLS_VERIFIED' and [r['label'] for r in value['cases']]==labels,'Incomplete native controls')
    require(value['rendered_images']==value['simulation_steps']==0 and value['temporary_scene_removed'] is True,'Unexpected native control behavior')
    for row,cls in zip(value['cases'],classes):require(row['expected']==row['observation']['classification']==cls,'Native control failure')


def check_sample(sample,evidence,frame,registry,modules):
    g=modules['dm54_geometry'];core=modules['capture_core'];f=frame['truth']['source_frame']
    require(sample['source_frame']==evidence['source_frame']==f and evidence['subframe']==0.,'Wrong measured frame')
    require(sample['time_seconds']==frame['truth']['time_seconds'] and sample['world_sample_id']==frame['world_id'],'Wrong measured clock/world')
    snap=g.snapshot_from_evidence(evidence)
    require(snap==sample['snapshot_before']==sample['snapshot_after']==frame['native']['original_snapshot'],
            'Mesh evidence does not reproduce the accepted image geometry')
    require(evidence['registry']==registry,'Wrong mesh ownership/coverage')
    require(sample['geometry_audit']['source_frame']==f,'Wrong actor audit time')
    core.check_geometry_audit(sample['geometry_audit']['geometry'],len(frame['truth']['people']))
    mat=sample['opaque_materials']
    require(mat['fingerprint']==frame['native']['materials'],'Material snapshot differs')
    require(len(mat['materials'])==mat['fingerprint']['materials'],'Missing optical profiles')
    expected={'alpha':1.,'transmission':0.,'backface_culling':False,'surface':'one_active_principled','volume':False,'displacement':False}
    names=[]
    for row in mat['materials']:
        require(set(row)==set(expected)|{'name'} and {k:v for k,v in row.items() if k!='name'}==expected,'Unsupported optical material')
        names.append(row['name'])
    used={x for row in evidence['objects'] if row['metadata']['type']=='MESH' for x in row['metadata']['material_names']}
    require(len(names)==len(set(names)) and set(names)==used,'Material coverage differs')
    g.world_geometry(evidence,registry)


def verify_measurements(root,data,modules):
    native=read(root,WORK+'/measurements.json');plan=read(root,WORK+'/plan.json')
    require(plan==make_plan(root),'Plan changed')
    require(native['schema']=='dancemotion.step59.native_measurement.v1' and native['status']=='ORACLE_VIEW_EVIDENCE_WRITTEN','Incomplete native measurement')
    require(native['semantics']==SEMANTICS and native['input_sha256']==plan['input_sha256'],'Measurement scope changed')
    require(native['new_rgb_images']==native['physics_steps']==0 and native['animation_rebuilt'] is False and native['native_scene_saved'] is False
            and native['learned_inference'] is False,'False render/physics/inference claim')
    require(native['blender_version']=='5.0.1','Wrong engine qualification')
    require(native['source_frames']==list(FRAMES) and [s['source_frame'] for s in native['samples']]==list(FRAMES),'Incomplete time coverage')
    require(type(native['elapsed_seconds']) in (int,float) and math.isfinite(native['elapsed_seconds']) and native['elapsed_seconds']>=0,'Invalid elapsed time')
    for name,key in [('surface_plan.json','surface_plan_sha256'),('native_controls.json','native_controls_sha256')]:
        require(sha(safe(root,WORK+'/'+name))==native[key],'Changed native evidence file')
    check_controls(read(root,WORK+'/native_controls.json'))
    room=native['room'];core=modules['capture_core']
    require(room['status']=='BOX_STAGE_NATIVE_VERIFIED' and room['room_surfaces_checked']==6 and room['perspective_projection_checks']==6400
            and room['projection_tolerance_px']==core.PROJECTION_TOLERANCE_PX
            and type(room['maximum_projection_error_px']) in (int,float) and 0<=room['maximum_projection_error_px']<=core.PROJECTION_TOLERANCE_PX,
            'Native original-room/camera audit incomplete')
    clip=read(root,'data/physics_step52.json')
    registry=modules['dm54_geometry'].registry_for(data['ids'],modules['surface_geometry'].body_capsules(modules['kinematics'].make_dancer()),clip['stage'])
    require(native['registry']==registry,'Native object registry differs')
    sample_plan=read(root,WORK+'/surface_plan.json');joint_counts=Counter();surface_counts=Counter();changes=Counter();previous={}
    for n,s in enumerate(native['samples'],1):
        f=s['source_frame'];frame=data['frames'][f]
        require(s['mesh_file']==f'{WORK}/meshes_{f:06d}.json.gz' and s['evidence_file']==f'{WORK}/evidence_{f:06d}.json','Unexpected evidence location')
        require(sha(safe(root,s['mesh_file']))==s['mesh_sha256'] and sha(safe(root,s['evidence_file']))==s['evidence_sha256'],'Evidence hash differs')
        ev=load_mesh(safe(root,s['mesh_file']));check_sample(s,ev,frame,registry,modules)
        if n==1:require(surface_plan(ev,registry)==sample_plan,'Material probe plan differs')
        expected=measure_frame(frame,[data['views'][v] for v in data['byframe'][f]],ev,sample_plan,modules)
        actual=read(root,s['evidence_file']);modules['dm54_geometry'].close_records(actual,expected)
        for view in actual['views'].values():
            for q in view['joint_queries']:
                cls=q['surface']['classification'];joint_counts[cls]+=1
                key=(q['camera_id'],q['person_id'],q['joint'])
                if key in previous and previous[key]!=cls:changes['joint_first_owner_classification_changes']+=1
                previous[key]=cls
            surface_counts.update(x['state'] for x in view['surface_samples'].values())
        print(f'STEP59_NEAREST_HIT_RECHECK {n}/{len(FRAMES)} frame={f} views=5',flush=True)
    require(sum(joint_counts.values())==8000 and sum(surface_counts.values())==125*len(sample_plan['samples']),'Incomplete queries')
    return native,sample_plan,{'joint_queries':sum(joint_counts.values()),'surface_queries':sum(surface_counts.values()),
          'material_samples_per_world':len(sample_plan['samples']),'joint_first_surface_counts':dict(joint_counts),
          'surface_exposure_counts':{k:surface_counts[k] for k in STATES},'temporal_changes':dict(changes)}


def verify_reader(root,old,new,modules,plan):
    io=modules['dm55_io'];store=io.Store(root,new.assets);sup=Supervisor(new,store,plan)
    require(new.observations==old.observations and new.supervision['world_samples']==old.supervision['world_samples'],'Sensor/world identity changed')
    fields={'observation_token','stream_token','timestamp_s','width','height','png_bytes'}
    for oid in new.by_id:
        a=old.inputs(io.Store(root,old.assets),[oid])[0];b=new.inputs(store,[oid])[0]
        require(a==b and set(b.__dataclass_fields__)==fields,'Truth leaked into sensor input')
        t=sup.target(oid);require(t['complete_pose']==store.resolve(new.supervised(oid)['world_sample']['joint_truth_ref']),'Incomplete target')
    groups=new.all_groups(budget=800);require(len(groups)==775,'Unexpected fixture subset count')
    allviews=[];bounds=[]
    buckets={wid:[] for wid in new.supervision['world_samples']}
    for oid in new.by_id:buckets[new.supervised(oid)['view']['world_sample_id']].append(oid)
    for wid,ids in buckets.items():
        baseline=sup.coverage(ids); require(sup.coverage(list(reversed(ids)))==baseline,'Coverage depends on order')
        require(not any(sup.coverage([],world_sample_id=wid)['sample_witnesses'].values()),'Empty inputs invented exposure')
        allviews.append(baseline);bounds.append(sum(bool(v) for v in baseline['sample_witnesses'].values()))
        cache={oid:store.resolve(new.supervised(oid)['view']['surface_exposure_ref']) for oid in ids}
        for size in range(1,len(ids)+1):
            for selected in itertools.combinations(ids,size):
                u=union_coverage(plan,{o:cache[o] for o in selected},list(selected),world_sample_id=wid)
                for sid,witnesses in u['sample_witnesses'].items():
                    require(witnesses==sorted(set(baseline['sample_witnesses'][sid])&set(selected)),'Unsupported fusion exposure')
    return {'subsets_checked':len(groups),'empty_selections_checked':len(buckets),
            'minimum_exposed_samples_all_views':min(bounds),'maximum_exposed_samples_all_views':max(bounds),
            'image_inputs_unchanged':True,'complete_hidden_targets_retained':True}, sorted(allviews,key=lambda r:r['world_sample_id'])


def verify(root,write=False):
    for name in ('failure.json','native_failure.json'):
        require(not safe(root,WORK+'/'+name,False).exists(),'Preserve the failed experiment; no success over failure files')
    package_check();modules=bind(root);data=inputs(root,modules)
    native,plan,counts=verify_measurements(root,data,modules)
    c=make_catalog(root,data,modules,native);reader,coverage=verify_reader(root,data['catalog'],c,modules,plan)
    expected={'observations':c.observations,'supervision':c.supervision,
              'artifacts':{'schema':'dancemotion.artifact_registry.v1','items':c.assets},
              'all_view_coverage':{'schema':'dancemotion.oracle_surface_union.v1','samples':coverage}}
    for name,obj in expected.items():
        path=safe(root,WORK+'/'+name+'.json',False)
        if write:publish(path,obj)
        else:require(read(root,WORK+'/'+name+'.json')==obj,'Changed supervisor index: '+name)
    from dm59_review import render_page
    html=render_page(root,data,c,plan,modules)
    for rel,raw in [(VIEW+'/index.html',html),(VIEW+'/review.js',(HERE/'review.js').read_bytes())]:
        if write:publish(safe(root,rel,False),raw)
        else:require(safe(root,rel).read_bytes()==raw,'Changed review page')
    checkpoint(root)
    hashes={p.relative_to(root).as_posix():sha(p) for folder in (WORK,VIEW) for p in safe(root,folder,False).rglob('*') if p.is_file() and p.name not in ('report.json','failure.json','native_failure.json')}
    report={'schema':'dancemotion.step59.verification.v1','status':'ORACLE_OBSTRUCTION_SEQUENCE_VERIFIED',
            'images_reused':125,'new_rgb_images':0,'source_frames':list(FRAMES),'camera_streams':5,'world_samples':25,
            **counts,**reader,'geometry_tolerance_m':1e-6,'projection_tolerance_px':.002,
            'surface_endpoint_tolerance_m':SURFACE_TOLERANCE_M,'output_sha256':hashes,
            'scope':'complete simulator targets plus sampled geometric exposure, not anatomical or image observability',
            'learned_inference':False,'sources_unchanged':True,'native_scene_saved':False,
            'verification':'separate-process recomputation from complete copied meshes using the inherited intersector',
            'limitations':['Sparse surface samples are not dense masks or body-part visibility fractions.',
              'Exposed surface samples do not make internal joint coordinates directly observed.',
              'Opaque two-sided pinhole geometric support, not lighting/blur/detection confidence.',
              'Cross-camera grouping and poses use simulator supervision; no learned fusion or association.',
              'Two fixed-stance performances and 25 sampled instants; no general physical/human claim.']}
    if write:publish(safe(root,WORK+'/report.json',False),report)
    else:require(read(root,WORK+'/report.json')==report,'Saved report differs')
    print('ORACLE_OBSTRUCTION_SEQUENCE_VERIFIED',flush=True)
    print(f'Images reused: 125 | Joint rays: 8000 | Surface rays: {counts["surface_queries"]} | New RGB: 0',flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--check-only',action='store_true');a=p.parse_args()
    verify(Path(a.project).expanduser().resolve(),not a.check_only)
