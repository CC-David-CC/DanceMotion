"""Extract existing evaluated meshes once per time. No rendering or pose assignment."""
from __future__ import annotations
import argparse, sys, time, traceback
from pathlib import Path

# Blender's --python execution does not promise the script directory on sys.path.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dm59_common import *
from dm59_binding import inputs
from dm59_measure import surface_plan, measure_frame, SEMANTICS


def run(root):
    package_check();modules=bind(root);data=inputs(root,modules)
    plan=read(root,WORK+'/plan.json');require(plan['input_sha256']==checkpoint(root),'Inputs changed after planning')
    core=modules['capture_core'];g=modules['dm54_geometry'];native=modules['dm54_native']
    bundle=core.bind_inputs(root,'data/physics_step52_inspection_report.json',schedule_file='data/step52/sequence_schedule.json')
    import bpy
    require(bpy.app.version_string=='5.0.1','Use accepted Blender 5.0.1')
    print('STEP59_NATIVE_CONTROLS',flush=True)
    controls=native.native_controls(bpy,core)
    publish(safe(root,WORK+'/native_controls.json',False),controls)
    print('NATIVE_SURFACE_CONTROLS_VERIFIED cases=7',flush=True)
    print('STEP59_LOAD_EXISTING_ANIMATION_NO_RENDER',flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(safe(root,bundle['blend_relative'])),load_ui=False,use_scripts=False)
    scene=bpy.context.scene;inspect=modules['inspection_scene'];capture=modules['capture']
    size=data['render_settings']['resolution']
    fixed=inspect.read_saved_inspection_metadata(scene,bundle['plan'],bundle['source_relative'],bundle['report']['source_sha256'],True)
    require(fixed==bundle['report']['fixed_cameras'],'Source camera inventory changed')
    require(capture.configure_render(scene,size)==data['render_settings'],'Render interpretation changed')
    rig=modules['kinematics'].make_dancer();caps=modules['surface_geometry'].body_capsules(rig)
    actors=inspect.rebind_actors(bpy,data['ids'],caps)
    registry=g.registry_for(data['ids'],caps,bundle['clip']['stage'])
    room=modules['stage_scene'].verify_stage_loaded(bpy,{**bundle['clip'],'frames':bundle['selected']})
    summary={'schema':'dancemotion.step59.native_measurement.v1','status':'ORACLE_VIEW_EVIDENCE_WRITTEN',
             'blender_version':bpy.app.version_string,'semantics':SEMANTICS,'registry':registry,
             'source_frames':list(FRAMES),'samples':[],'room':room,
             'new_rgb_images':0,'physics_steps':0,'animation_rebuilt':False,'native_scene_saved':False,
             'camera_pose_source':'accepted per-observation calibration; no new camera object required',
             'learned_inference':False,'input_sha256':plan['input_sha256']}
    sample_plan=None;started=time.perf_counter()
    for n,f in enumerate(FRAMES,1):
        frame=data['frames'][f];source=frame['source']
        print(f'STEP59_EVALUATE_SAMPLE {n}/{len(FRAMES)} frame={f}',flush=True)
        audit=capture.audit_sample(bpy,bundle,source,actors,rig,caps)
        before=modules['lighting_study'].nonlighting_snapshot(bpy,scene,size)
        material=native.opaque_materials(scene)
        require(before==frame['native']['original_snapshot'],'Native geometry/cameras differ from accepted images')
        require(material['fingerprint']==frame['native']['materials'],'Materials differ from accepted images')
        modules['stage_scene'].verify_lighting(bpy,scene,bundle['clip']['stage']['lighting'])
        evidence=native.collect_native(bpy,scene,size,registry)
        require(g.snapshot_from_evidence(evidence)==before,'Copied mesh does not match native scene')
        if sample_plan is None:
            sample_plan=surface_plan(evidence,registry)
            publish(safe(root,WORK+'/surface_plan.json',False),sample_plan)
            print('STEP59_MATERIAL_PROBES_PER_WORLD '+str(len(sample_plan['samples'])),flush=True)
        rel=f'{WORK}/meshes_{f:06d}.json.gz';save_mesh(safe(root,rel,False),evidence)
        result=measure_frame(frame,[data['views'][v] for v in data['byframe'][f]],evidence,sample_plan,modules,progress=True)
        outrel=f'{WORK}/evidence_{f:06d}.json';publish(safe(root,outrel,False),result)
        after=modules['lighting_study'].nonlighting_snapshot(bpy,scene,size)
        require(after==before and native.opaque_materials(scene)==material,'Measurement changed the scene')
        require(capture.observe_render_settings(scene)==data['render_settings'],'Measurement changed render settings')
        summary['samples'].append({'source_frame':f,'time_seconds':source['time_seconds'],'world_sample_id':frame['world_id'],
            'mesh_file':rel,'mesh_sha256':sha(safe(root,rel)),'evidence_file':outrel,'evidence_sha256':sha(safe(root,outrel)),
            'snapshot_before':before,'snapshot_after':after,'geometry_audit':audit,'opaque_materials':material})
        print(f'STEP59_SAMPLE_WRITTEN {n}/{len(FRAMES)} frame={f}',flush=True)
    core.recheck_inputs(root,bundle['input_sha256']);checkpoint(root)
    summary['elapsed_seconds']=time.perf_counter()-started
    summary['surface_plan_sha256']=sha(safe(root,WORK+'/surface_plan.json'))
    summary['native_controls_sha256']=sha(safe(root,WORK+'/native_controls.json'))
    publish(safe(root,WORK+'/measurements.json',False),summary)
    print('ORACLE_VIEW_EVIDENCE_WRITTEN joint_queries=8000 new_RGB_images=0',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    root=Path(a.project).expanduser().resolve()
    try:run(root)
    except Exception as e:
        dest=safe(root,WORK+'/native_failure.json',False)
        if dest.parent.is_dir() and not dest.exists():publish(dest,{'status':'STEP59_NATIVE_STOP','error':str(e),'traceback':traceback.format_exc()})
        print('STEP59_STOP: '+str(e),flush=True);raise
