"""Read the existing Blender animation; never render, bake, save or simulate."""
from __future__ import annotations
import argparse
import importlib
import math
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dm54_common import *
from dm54_binding import bind_inputs
from dm54_geometry import *


def collect_native(bpy, scene, size, registry):
    """Copy evaluated local meshes, matrices and Blender's own tessellation.

The copied local vertices reproduce the existing nonlighting snapshot hash.
World coordinates are subsequently derived in double precision. Temporary
meshes are always freed; original datablocks are never edited.
"""
    from inspection_scene import signature
    graph = bpy.context.evaluated_depsgraph_get()
    require(not any(item.is_instance for item in graph.object_instances), 'Generated object instances are outside this measured profile')
    mesh_names = {o.name for o in scene.objects if o.type == 'MESH'}
    require(mesh_names == set(registry), 'Missing or unregistered rendered mesh')
    objects = []
    for obj in sorted(scene.objects, key=lambda o:o.name):
        if obj.type == 'LIGHT': continue
        require(obj.type in ('MESH','CAMERA') and not obj.hide_render, 'Unsupported/hidden scene object: '+obj.name)
        require(obj.instance_type == 'NONE', 'Object instancing is not supported by this evidence profile')
        require(not list(obj.modifiers), 'Modifiers need an explicit render/viewport parity qualification')
        evaluated = obj.evaluated_get(graph)
        meta = {'name':obj.name, 'type':obj.type, 'hide_render':obj.hide_render,
                'matrix_world':[list(r) for r in evaluated.matrix_world]}
        row = {'metadata':meta}
        if obj.type == 'CAMERA':
            meta['camera'] = signature(evaluated,size); meta['dof'] = obj.data.dof.use_dof
        else:
            require(not obj.hide_viewport and not obj.hide_get(), 'Viewport/render mesh visibility differs')
            mesh = evaluated.to_mesh()
            try:
                mesh.calc_loop_triangles()
                meta['material_names'] = [m.name if m else None for m in mesh.materials]
                meta['vertex_count'] = len(mesh.vertices)
                meta['polygons'] = [list(p.vertices) for p in mesh.polygons]
                row['vertices_local'] = [list(v.co) for v in mesh.vertices]
                row['loop_triangles'] = [{'vertices':list(t.vertices),'polygon_index':int(t.polygon_index)}
                                         for t in mesh.loop_triangles]
            finally:
                evaluated.to_mesh_clear()
        objects.append(row)
    return {'schema':MESH_SCHEMA, 'source_frame':scene.frame_current, 'subframe':scene.frame_subframe,
            'registry':registry, 'objects':objects}


def opaque_materials(scene):
    """Current fixture is opaque, two-sided, Principled-only; reject silent extensions."""
    from capture_lighting import material_snapshot
    fingerprint = material_snapshot(scene)
    mats = {m.name:m for o in scene.objects if o.type == 'MESH' for m in o.data.materials if m}
    result = []
    for name, m in sorted(mats.items()):
        require(not m.use_backface_culling, 'Backface-culled material outside two-sided ray semantics')
        nodes = list(m.node_tree.nodes)
        shaders = [n for n in nodes if n.type == 'BSDF_PRINCIPLED']
        outputs = [n for n in nodes if n.type == 'OUTPUT_MATERIAL']
        require(len(shaders)==1 and len(outputs)==1, 'Unqualified material graph')
        shader,output = shaders[0],outputs[0]
        require(output.is_active_output and not shader.mute and not output.mute, 'Inactive/muted shader')
        require(not output.inputs['Volume'].is_linked and not output.inputs['Displacement'].is_linked,
                'Volume/displacement requires a different surface model')
        links = list(output.inputs['Surface'].links)
        require(len(links)==1 and links[0].from_node==shader, 'Unqualified surface shader link')
        require(not shader.inputs['Alpha'].is_linked and shader.inputs['Alpha'].default_value == 1., 'Transparent surface')
        require(not shader.inputs['Transmission Weight'].is_linked and
                shader.inputs['Transmission Weight'].default_value == 0., 'Transmitting surface')
        result.append({'name':name,'alpha':1.,'transmission':0.,'backface_culling':False,
                       'surface':'one_active_principled','volume':False,'displacement':False})
    require(result, 'No opaque materials measured')
    return {'fingerprint':fingerprint,'materials':result}


def native_controls(bpy, core):
    """Known native evaluated-mesh controls in a temporary, separate scene.

These are isolated geometry controls, not extra dancers or extra RGB renders.
The shape-key case checks that extraction reads deformation, not obj.data.
"""
    old_scene=bpy.context.window.scene
    temp=bpy.data.scenes.new('Step54IsolatedControls')
    created=[]
    try:
        bpy.context.window.scene=temp
        registry={}
        for name,z,owner,primitive in [('Step54Front',-2.,'B','forearm'),('Step54Back',-4.,'A','torso')]:
            mesh=bpy.data.meshes.new(name+'Mesh')
            mesh.from_pydata([(-1.,-1.,z),(1.,-1.,z),(0.,1.,z)],[],[(0,1,2)]);mesh.update()
            obj=bpy.data.objects.new(name,mesh);temp.collection.objects.link(obj);created.append((obj,mesh))
            registry[name]={'owner_id':owner,'kind':'dancer','primitive':primitive,'part':'mesh'}
        registry=dict(sorted(registry.items()))
        sig={'resolution':[1280,720], 'matrix_world':[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]],
             'type':'PERSP','ortho_scale':6.,'lens':20.,'sensor_fit':'HORIZONTAL',
             'sensor_width':36.,'sensor_height':20.25,'shift':[0.,0.],'clip':[0.05,100.]}
        cam=core.calibration(sig)
        from mesh_rays import MeshRayIndex
        rows=[]
        def check(label, target, owner, expected, expected_object=None):
            bpy.context.view_layer.update()
            ev=collect_native(bpy,temp,(1280,720),registry)
            geo=world_geometry(ev,registry)
            idx=MeshRayIndex(geo['vertices'],geo['triangles'],geo['object_names'])
            obs=surface_observation(target,cam,owner,geo,idx)
            require(obs['classification']==expected, 'Native control failed: '+label)
            if expected_object is not None:require(obs['hit']['object_name']==expected_object,'Native nearest object mismatch')
            rows.append({'label':label,'expected':expected,'observation':obs,
                         'evaluated_scene_snapshot':snapshot_from_evidence(ev)})
        check('other_dancer_nearest',[0.,0.,-5.],'A','other_dancer','Step54Front')
        check('same_owner_different_primitive',[0.,0.,-5.],'B','same_dancer','Step54Front')
        check('excluded_joint_endpoint',[0.,0.,-2.],'A','no_intersection')
        check('out_of_image',[100.,0.,-5.],'A','outside_camera_domain')
        front=created[0][0]
        front.shape_key_add(name='Basis');key=front.shape_key_add(name='OccluderAway')
        for p in key.data:p.co.x+=3.
        key.value=1.
        check('evaluated_shape_key_reveals_back',[0.,0.,-5.],'A','same_dancer','Step54Back')
        created[1][0].location.x=3.
        check('no_surface',[0.,0.,-5.],'A','no_intersection')
        key.value=0.;front.location.z=1.98  # Front triangle is before the 5 cm clipping plane.
        check('near_plane_excludes_front',[0.,0.,-5.],'A','no_intersection')
        return {'status':'NATIVE_SURFACE_CONTROLS_VERIFIED','cases':rows,
                'rendered_images':0,'simulation_steps':0,'temporary_scene_removed':True}
    finally:
        bpy.context.window.scene=old_scene
        for obj,mesh in created:
            bpy.data.objects.remove(obj,do_unlink=True)
            if mesh.users==0:bpy.data.meshes.remove(mesh)
        bpy.data.scenes.remove(temp)


def run(args):
    root=Path(args.project).expanduser().resolve()
    verify_package()
    modules,bundle,manifests,inputs=bind_inputs(root)
    core=modules['capture_core'];base=manifests['single_small']
    plan=strict(safe(root,WORK+'/plan.json').read_bytes())
    require(plan['input_sha256']==inputs,'Bound inputs changed after planning')
    target=safe(root,WORK+'/observations.json',False)
    require(not target.exists(),'Observation output occupied')
    import bpy
    require(bpy.app.version_string=='5.0.1','Expected accepted Blender 5.0.1')
    print('STEP54_NATIVE_CONTROLS',flush=True)
    controls=native_controls(bpy,core)
    publish(safe(root,WORK+'/native_controls.json',False),controls)
    print('NATIVE_SURFACE_CONTROLS_VERIFIED cases='+str(len(controls['cases'])),flush=True)
    print('STEP54_LOAD_EXISTING_ANIMATION_NO_RENDER',flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(safe(root,bundle['blend_relative'])),load_ui=False,use_scripts=False)
    scene=bpy.context.scene
    inspect=modules['inspection_scene']
    fixed=inspect.read_saved_inspection_metadata(scene,bundle['plan'],bundle['source_relative'],bundle['report']['source_sha256'],True)
    require(fixed==bundle['report']['fixed_cameras'],'Native fixed camera signatures changed')
    capture=importlib.import_module('capture')
    require(Path(capture.__file__).resolve()==root/'tools/capture_step40/capture.py','Foreign capture helper')
    size=base['render_settings']['resolution']
    require(capture.configure_render(scene,size)==base['render_settings'],'Native render/color settings differ from accepted images')
    # Configure the same camera interpretation, but never invoke the render operator.
    rig=modules['kinematics'].make_dancer();capsules=modules['surface_geometry'].body_capsules(rig)
    actors=inspect.rebind_actors(bpy,bundle['plan']['ids'],capsules)
    registry=registry_for(bundle['plan']['ids'],capsules,bundle['clip']['stage'])
    sparse={**bundle['clip'],'frames':bundle['selected']}
    room=modules['stage_scene'].verify_stage_loaded(bpy,sparse)
    frame_truth={f['source_frame']:f for f in base['frames']}
    from mesh_rays import MeshRayIndex
    output={'schema':'dancemotion.first_surface_observations.v1','status':'FIRST_SURFACE_OBSERVATIONS_WRITTEN',
            'semantics':SEMANTICS,'input_sha256':inputs,'source_frames':list(FRAMES),
            'person_ids':bundle['plan']['ids'],'capture_annotations':plan['capture_annotations'],
            'registry':registry,'native':{'blender_version':bpy.app.version_string,'room':room,
                                         'controls_file':WORK+'/native_controls.json'},
            'samples':[],'queries':[], 'rendered_images':0,'animation_rebuilt':False,
            'native_scene_saved':False,'simulation_steps':0,'visibility_evaluated':False}
    start=time.perf_counter()
    for n,frame in enumerate(bundle['selected'],1):
        number=frame['frame'];truth=frame_truth[number]
        print(f'STEP54_EVALUATE_SAMPLE {n}/3 frame={number}',flush=True)
        audit=capture.audit_sample(bpy,bundle,frame,actors,rig,capsules)
        material=opaque_materials(scene)
        before=modules['lighting_study'].nonlighting_snapshot(bpy,scene,size)
        images=[im for im in base['images'] if im['source_frame']==number]
        require(all(before['sha256']==im['native_witness']['scene_snapshot_before'] for im in images),
                'Evaluated scene differs from the scene used for accepted RGB')
        accepted_material=next(im for im in manifests['single_soft']['images'] if im['source_frame']==number)['native_witness']['materials_before']
        require(material['fingerprint']==accepted_material,'Materials differ from accepted lighting captures')
        ev=collect_native(bpy,scene,size,registry)
        require(snapshot_from_evidence(ev)==before,'Copied mesh evidence does not reproduce native snapshot')
        geom=world_geometry(ev,registry)
        index=MeshRayIndex(geom['vertices'],geom['triangles'],geom['object_names'])
        rel=f'{WORK}/meshes_{number:06d}.json.gz'
        save_gzip(safe(root,rel,False),ev)
        sample={'source_frame':number,'time_seconds':frame['time_seconds'],
                'mesh_file':rel,'mesh_sha256':sha(safe(root,rel)), 'snapshot_before':before,
                'geometry_audit':audit,'opaque_materials':material,
                'mesh_objects':len(registry),'vertices':len(geom['vertices']),'triangles':len(geom['triangles']),
                'native_projected_joint_pixels':{}}
        for im in images:
            camid=im['camera_id'];cam=scene.objects[camid];scene.camera=cam;bpy.context.view_layer.update()
            pixels=capture.native_pixels(bpy,scene,cam,truth,base['cameras'][camid])
            sample['native_projected_joint_pixels'][camid]=pixels
            rows=query_rows(truth,im,base['cameras'][camid],geom,index)
            output['queries'].extend(rows)
            print(f'STEP54_SURFACE_QUERIES frame={number} camera={camid} count={len(rows)} totals={counts(rows)}',flush=True)
        after=modules['lighting_study'].nonlighting_snapshot(bpy,scene,size)
        require(after==before and opaque_materials(scene)==material,'Surface querying changed scene geometry or materials')
        require(capture.observe_render_settings(scene)==base['render_settings'],'Render settings changed')
        sample['snapshot_after']=after;output['samples'].append(sample)
    require(len(output['queries'])==3840,'Incomplete query count')
    recheck(root,inputs)
    output.update(inputs_unchanged=True,elapsed_seconds=time.perf_counter()-start)
    publish(target,output)
    print('FIRST_SURFACE_OBSERVATIONS_WRITTEN queries=3840 new_RGB_images=0',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    try:run(args)
    except Exception as e:
        root=Path(args.project).expanduser().resolve()
        f=safe(root,WORK+'/native_failure.json',False)
        if f.parent.is_dir() and not f.exists():publish(f,{'status':'STEP54_NATIVE_STOP','error':str(e),'traceback':traceback.format_exc()})
        print('STEP54_STOP: '+str(e),flush=True);raise
if __name__=='__main__': main()
