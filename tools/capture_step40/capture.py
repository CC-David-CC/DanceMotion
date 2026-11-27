"""Render explicitly scheduled original camera images from the hash-bound Step 39 saved animation.

Run with Blender 5.0.1. Source and .blend files and bodies are never written. Existing cameras stay fixed;
only explicitly added cameras receive poses from a declared trajectory.
A declared capture lighting request may replace only owned room lights/world
in the disposable session; materials, exposure and source animation stay fixed.
Apart from that declared illumination, only the active camera, sampled time and
explicit render settings change in this disposable session. No scene builder, pose setter, bake or simulator runs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import capture_core as core


def configure_render(scene, size):
    r=scene.render
    core.require(r.engine=='BLENDER_EEVEE','Expected the existing EEVEE scene')
    r.resolution_x,r.resolution_y=size;r.resolution_percentage=100
    r.pixel_aspect_x=r.pixel_aspect_y=1.0
    r.use_border=False;r.use_crop_to_border=False
    r.use_compositing=False;r.use_sequencer=False;r.use_multiview=False
    r.film_transparent=False;r.use_motion_blur=False
    r.image_settings.file_format='PNG';r.image_settings.color_mode='RGB';r.image_settings.color_depth='8'
    r.use_file_extension=True;r.use_overwrite=False;r.use_placeholder=False
    scene.eevee.taa_render_samples=128
    scene.eevee.shadow_ray_count=4;scene.eevee.shadow_step_count=8
    core.require(scene.eevee.use_shadows,'Scene shadow casting disabled')
    core.require(len(scene.view_layers)==1,'Multiple view layers are outside this smoke profile')
    core.require(not any(m.camera for m in scene.timeline_markers),'Camera-bound markers could override recording selection')
    return observe_render_settings(scene)


def observe_render_settings(scene):
    from lighting_study import color_settings
    r=scene.render
    return {'engine':r.engine,'resolution':[r.resolution_x,r.resolution_y],
            'percentage':r.resolution_percentage,'pixel_aspect':[r.pixel_aspect_x,r.pixel_aspect_y],
            'motion_blur':r.use_motion_blur,
            'depth_of_field':any(o.data.dof.use_dof for o in scene.objects if o.type=='CAMERA'),
            'border':r.use_border,'crop':r.use_crop_to_border,'compositing':r.use_compositing,
            'sequencer':r.use_sequencer,'multiview':r.use_multiview,'transparent_film':r.film_transparent,
            'format':r.image_settings.file_format,'color_mode':r.image_settings.color_mode,
            'color_depth':r.image_settings.color_depth,'samples':scene.eevee.taa_render_samples,
            'shadow_rays':scene.eevee.shadow_ray_count,'shadow_steps':scene.eevee.shadow_step_count,
            'color_management':color_settings(scene)}


def audit_sample(bpy, bundle, frame, actors, rig, capsules):
    from inspection_scene import evaluate_pose, actor_objects, signature
    from render_scene import audit_actor
    scene=bpy.context.scene;scene.frame_set(frame['frame'],subframe=0.0);bpy.context.view_layer.update()
    core.require(scene.frame_current==frame['frame'] and scene.frame_subframe==0.0,'Wrong capture sample')
    size=bundle['clip']['stage']['capture_rig']['resolution']
    for name in core.CAMERAS:
        cam=scene.objects[name]
        core.require(signature(cam,size)==bundle['report']['fixed_cameras'][name],f'Recording camera changed: {name}')
        core.require(not cam.animation_data and not cam.data.animation_data and not cam.parent
                     and not cam.constraints and not cam.data.dof.use_dof,'Recording camera is not fixed pinhole')
    present={p['id'] for p in frame['people']}
    for pid,parts in actors.items():
        for obj in actor_objects(parts):
            core.require(obj.hide_render == (pid not in present) and obj.hide_viewport == (pid not in present),
                         f'Wrong presence: {pid}')
    summary={'shoe_vertices_checked':0,'body_primitives_checked':0,
             'max_shoe_vertex_error_m':0.,'max_body_transform_error_m':0.,'max_shoe_clearance_error_m':0.}
    graph=bpy.context.evaluated_depsgraph_get()
    for person in frame['people']:
        positions,surface=evaluate_pose(rig,capsules,person)
        values=audit_actor(actors[person['id']],positions,surface,capsules,graph)
        for key,value in values.items():
            summary[key]=max(summary[key],value) if key.startswith('max_') else summary[key]+value
    core.check_geometry_audit(summary,len(frame['people']))
    return {'source_frame':frame['frame'],'geometry':summary}


def native_pixels(bpy, scene, cam, frame, calibration):
    import math
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view
    w,h=calibration['native_signature']['resolution'];result={}
    for person in frame['people']:
        result[person['id']]={}
        for name,point in person['joints_world_m'].items():
            v=world_to_camera_view(scene,cam,Vector(point))
            uv=[float(v.x*w),float((1-v.y)*h)]
            expected=core.project(point,calibration)
            core.require(math.dist(uv,expected['pixel_xy'])<=core.PROJECTION_TOLERANCE_PX,
                         f'Projection mismatch {cam.name}/{name}: {uv} vs {expected["pixel_xy"]}')
            # Framing is an experiment constraint, checked by the room/path audit.
            # Off-image coordinates remain unmodified measured projection labels.
            result[person['id']][name]=uv
    return result


def run(args):
    root=Path(args.project).expanduser().resolve()
    schedule_file=getattr(args,'schedule',None)
    frames=None if schedule_file is not None else core.parse_frames(args.frames or '301,551,1101')
    name=core.output_name(args.output_name)
    data_dir=core.safe_path(root,'data/'+name,must_exist=False)
    image_dir=core.safe_path(root,'renders/'+name,must_exist=False)
    core.require(not data_dir.exists() and not image_dir.exists(),'Output exists; keep it and choose a fresh --output-name')
    print('STEP40_CHECK_VERIFIED_INPUTS',flush=True)
    bundle=core.bind_inputs(root,args.inspection_report,frames,schedule_file=schedule_file,
                            lighting_request_file=getattr(args,'lighting_request',None), camera_request_file=getattr(args,'camera_request',None))
    frames=tuple(f['frame'] for f in bundle['selected'])
    from capture_cameras import order, camera_at, sample_native, prepare_native as prepare_camera_native, original_snapshot
    camera_order=order(bundle)
    total_images=len(frames)*len(camera_order)
    import bpy
    from inspection_scene import read_saved_inspection_metadata, rebind_actors, signature
    from stage_scene import verify_stage_loaded, verify_lighting
    from lighting_study import nonlighting_snapshot, color_settings
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    core.require(bpy.app.version[:2]==(5,0) and bpy.app.version_string==bundle['report']['blender_version'],
                 'Use the Blender version that verified the input animation (5.0.1)')
    started=time.perf_counter()
    print('STEP40_LOAD_EXISTING_ANIMATION_NO_BAKE',flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(core.safe_path(root,bundle['blend_relative'])),load_ui=False,use_scripts=False)
    scene=bpy.context.scene
    fixed=read_saved_inspection_metadata(scene,bundle['plan'],bundle['source_relative'],bundle['report']['source_sha256'],True)
    core.require(fixed==bundle['report']['fixed_cameras'],'Native fixed-camera signatures differ from receipt')
    core.require(set(o.name for o in scene.objects if o.type=='CAMERA')==set(core.CAMERAS)|{'inspection_camera'},
                 'Unexpected scene camera set')
    size=bundle['clip']['stage']['capture_rig']['resolution']
    settings=configure_render(scene,size)
    # Shared room/camera audit, restricted to these ORIGINAL samples only. The
    # entire source was already validated against the complete recording above.
    sparse={**bundle['clip'],'frames':bundle['selected']}
    checked_room=verify_stage_loaded(bpy,sparse)
    # Publish the helper's numerical audit, not its historical no-export wording.
    room={k:v for k,v in checked_room.items() if k!='limitations'}
    room['scope']='Existing shared room/camera checker on the declared selected source samples; images produced separately.'
    from capture_lighting import effective_lighting, prepare_native, material_snapshot
    capture_light=effective_lighting(bundle)
    lighting_audit=None
    if bundle.get('capture_lighting') is not None:
        lighting_audit=prepare_native(bpy,bundle,size)
        print(f'CAPTURE_LIGHTING_ONLY_VERIFIED id={bundle["capture_lighting"]["id"]} samples={len(frames)}',flush=True)
        core.require(observe_render_settings(scene)==settings,'Lighting replacement changed render/color settings')
    camera_audit=None
    if bundle.get('camera_request') is not None:
        camera_audit=prepare_camera_native(bpy,bundle,size)
        core.require(observe_render_settings(scene)==settings,'Camera addition changed render settings')
        print(f'CAPTURE_CAMERA_TRAJECTORY_NATIVE_VERIFIED samples={len(camera_audit["samples"])}',flush=True)
    rig=make_dancer();capsules=body_capsules(rig)
    actors=rebind_actors(bpy,bundle['plan']['ids'],capsules)
    manifest=core.dataset_header(bundle,name)
    manifest['render_settings']=settings
    manifest['native_checks']={'blender_version':bpy.app.version_string,
        'readback_source_sha256':bundle['report']['source_sha256'], 'room':room,'frame_geometry':[]}
    if lighting_audit is not None:
        manifest['native_checks']['capture_lighting']=lighting_audit
    if camera_audit is not None:
        manifest['native_checks']['camera_addition']=camera_audit
    data_dir.mkdir(parents=True,exist_ok=False);image_dir.mkdir(parents=True,exist_ok=False)
    # Only after claiming new output directories do we write a failure receipt.
    try:
        ordinal=0
        for sample_index,(source,truth) in enumerate(zip(bundle['selected'],manifest['frames'])):
            print(f'CAPTURE_SAMPLE {sample_index+1}/{len(frames)} frame={source["frame"]} recorded_t={source["time_seconds"]:.17g}s',flush=True)
            audit=audit_sample(bpy,bundle,source,actors,rig,capsules)
            manifest['native_checks']['frame_geometry'].append(audit)
            if camera_audit is not None:
                manifest['camera_samples'][str(source['frame'])]=sample_native(bpy,bundle,source,size)
            shared_snapshot=None
            for name_cam in camera_order:
                ordinal+=1;cam=scene.objects[name_cam];scene.camera=cam;bpy.context.view_layer.update()
                cal=camera_at(manifest,source['frame'],name_cam)
                core.require(signature(cam,size)==cal['native_signature'],'Active camera differs from sampled calibration')
                core.require(observe_render_settings(scene)==settings,'Render settings changed before image')
                lighting_before=verify_lighting(bpy,scene,capture_light)
                materials_before=material_snapshot(scene) if lighting_audit is not None or camera_audit is not None else None
                original_before=original_snapshot(bpy,scene,size,bundle) if camera_audit is not None else None
                before=nonlighting_snapshot(bpy,scene,size)
                core.require(shared_snapshot is None or shared_snapshot==before['sha256'],
                             'Cross-camera evaluated state mismatch')
                shared_snapshot=before['sha256']
                pixels=native_pixels(bpy,scene,cam,truth,cal)
                relative=core.image_relative(name,name_cam,source['frame'],camera_order=camera_order)
                path=core.safe_path(root,relative,must_exist=False)
                core.require(not path.exists(),'Image became occupied')
                scene.render.filepath=str(path)
                print(f'CAPTURE_RENDER {ordinal}/{total_images} camera={name_cam} source_frame={source["frame"]}',flush=True)
                status=bpy.ops.render.render(write_still=True)
                core.require(status=={'FINISHED'},'Render did not finish')
                bpy.context.view_layer.update()
                core.require(scene.camera==cam and scene.frame_current==source['frame'] and scene.frame_subframe==0.,
                             'Render changed camera or time')
                core.require(observe_render_settings(scene)==settings,'Render settings changed during image')
                after=nonlighting_snapshot(bpy,scene,size)
                core.require(before==after,'Render changed evaluated geometry/cameras')
                core.require(verify_lighting(bpy,scene,capture_light)==lighting_before,
                             'Lighting changed during capture')
                core.require(color_settings(scene)==settings['color_management'],'Color management changed')
                entry={'source_frame':source['frame'],'time_seconds':source['time_seconds'],
                       'camera_id':name_cam,'path':relative,'file':core.png_info(path,size),
                       'people':core.expected_image_people(truth,cal),
                       'native_witness':{'active_camera':scene.camera.name,'source_frame':scene.frame_current,
                          'frame_subframe':scene.frame_subframe,'camera_signature':signature(cam,size),
                          'scene_snapshot_before':before['sha256'],'scene_snapshot_after':after['sha256'],
                          'projected_joint_pixels':pixels}}
                if lighting_audit is not None:
                    materials_after=material_snapshot(scene)
                    core.require(materials_before==materials_after,'Materials changed during capture')
                    entry['native_witness'].update(materials_before=materials_before,materials_after=materials_after,
                        lighting_before=lighting_before,lighting_after=verify_lighting(bpy,scene,capture_light))
                if camera_audit is not None:
                    original_after=original_snapshot(bpy,scene,size,bundle)
                    materials_after=material_snapshot(scene)
                    core.require(original_before==original_after and materials_before==materials_after,'Camera capture changed original scene/materials')
                    entry['native_witness'].update(original_snapshot_before=original_before,original_snapshot_after=original_after,
                                                  materials_before=materials_before,materials_after=materials_after)
                manifest['images'].append(entry)
                print(f'CAPTURE_IMAGE_SAVED {ordinal}/{total_images} {relative}',flush=True)
        core.recheck_inputs(root,bundle['input_sha256'])
        manifest['native_checks']['inputs_unchanged']=True
        manifest['elapsed_seconds']=time.perf_counter()-started
        manifest['implementation_sha256']={p.name:core.sha_file(p) for p in HERE.iterdir() if p.is_file()}
        # The same independent read-only verifier is also invoked in a separate
        # standard Python process by run.sh. No report is published here.
        core.verify_annotations(root,manifest,bundle)
        preview=core.preview_html(manifest)
        core.publish(image_dir/'index.html',preview)
        manifest['preview']={'path':str((image_dir/'index.html').relative_to(root)), 'sha256':core.sha_bytes(preview)}
        core.publish(data_dir/'annotations.json',manifest)
        print('DECLARED_CAMERA_CAPTURE_RENDERED' if camera_audit is not None else 'FIXED_CAMERA_CAPTURE_RENDERED',flush=True)
        print(f'Images: {total_images} | Selected frames: '+','.join(map(str,frames)),flush=True)
        print('Annotations: '+str(data_dir/'annotations.json'),flush=True)
        print('No .blend saved, no simulation stepped. Separate verification follows.',flush=True)
    except Exception as error:
        failure={'status':'STEP40_CAPTURE_FAILED','error':str(error),'traceback':traceback.format_exc(),
                 'completed_images':len(manifest['images']),'success_report_written':False}
        if not (data_dir/'failure.json').exists():core.publish(data_dir/'failure.json',failure)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',default='.')
    p.add_argument('--inspection-report',default='data/physics_step39_inspection_report.json')
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--frames',default=None,help='Three-frame smoke selection')
    selection.add_argument('--schedule',help='Project-relative hash-bound sequence schedule JSON')
    p.add_argument('--lighting-request',help='Project-relative declared capture illumination JSON; source scene remains immutable')
    p.add_argument('--camera-request',help='Hash-bound declared camera trajectories; fixed cameras remain strictly checked')
    p.add_argument('--output-name',default='capture_step40')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    run(args)


if __name__=='__main__':
    try:main()
    except Exception as error:
        print('STEP40_STOP: '+str(error),flush=True)
        raise
