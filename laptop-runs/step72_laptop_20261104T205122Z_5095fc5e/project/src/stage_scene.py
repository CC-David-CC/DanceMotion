"""Blender adapter for the explicit box-stage environment.

No motion law, actor rig, shoe deformation or second animation path lives here.
Actors and native playback continue through render_scene and inspection_scene.
This step does not export perspective sensor annotations or surface rays.
"""
from __future__ import annotations
import itertools
import math

from box_stage import camera_matrix, project, validate_stage
from stage_lighting import validate_lighting


def room_objects(spec):
    w,d,h=spec['room']['interior_m'];t=spec['room']['wall_thickness_m']
    return {
        'Ground':((0,0,-t/2),(w+2*t,d+2*t,t),'floor'),
        'Room.WallEast':((w/2+t/2,0,h/2),(t,d+2*t,h),'wall'),
        'Room.WallWest':((-w/2-t/2,0,h/2),(t,d+2*t,h),'wall'),
        'Room.WallNorth':((0,d/2+t/2,h/2),(w,t,h),'wall'),
        'Room.WallSouth':((0,-d/2-t/2,h/2),(w,t,h),'wall'),
        'Room.Ceiling':((0,0,h+t/2),(w+2*t,d+2*t,t),'ceiling'),
    }


def build_environment(bpy, scene, spec, colors, ids):
    from mathutils import Vector
    from render_scene import material
    validate_stage(spec)
    # SOLID viewport remains an inexpensive inspection mode. EEVEE is configured
    # for the native scene so optional Rendered view uses these actual lights.
    scene.render.engine=spec['lighting']['engine']
    colors['floor']=material('RoomFloor',(0.24,0.20,0.16))
    colors['wall']=material('RoomWalls',(0.65,0.68,0.72))
    colors['ceiling']=material('RoomCeiling',(0.8,0.8,0.8))
    for mat in colors.values():
        mat.use_nodes=True
        nodes=mat.node_tree.nodes
        shader=next((n for n in nodes if n.type=='BSDF_PRINCIPLED'),None)
        if shader is None: raise RuntimeError('Expected Principled shader in new material')
        shader.inputs['Base Color'].default_value=mat.diffuse_color
        shader.inputs['Roughness'].default_value=0.75
    for name,(center,size,kind) in room_objects(spec).items():
        bpy.ops.mesh.primitive_cube_add(size=1,location=center)
        obj=bpy.context.object;obj.name=name;obj.scale=size
        obj.data.materials.append(colors[kind]);obj['purpose']='fixed_room_surface'
    apply_lighting(bpy, scene, spec['lighting'])
    rig=spec['capture_rig'];cameras={};scopes={}
    for setting in rig['cameras']:
        name=setting['id'];data=bpy.data.cameras.new(name)
        cam=bpy.data.objects.new(name,data);scene.collection.objects.link(cam)
        cam.location=setting['location_m']
        cam.rotation_euler=(Vector(setting['target_m'])-cam.location).to_track_quat('-Z','Y').to_euler()
        data.type='PERSP';data.lens=rig['lens_mm'];data.sensor_fit=rig['sensor_fit']
        data.sensor_width=rig['sensor_width_mm'];data.sensor_height=rig['sensor_height_mm']
        data.shift_x,data.shift_y=rig['shift'];data.clip_start,data.clip_end=rig['clip_m']
        data.dof.use_dof=False;cam['purpose']='fixed_recording_camera'
        cameras[name]=(cam,tuple(rig['resolution']))
        scopes[name]={'purpose':'scene','target_ids':ids,'coverage':'body'}
    return bpy.data.objects['Ground'],cameras,scopes


def apply_lighting(bpy, scene, lighting):
    """Apply explicit ceiling-light data; never touch bodies, cameras or materials.

    The same adapter is used during scene construction and the lighting study.
    Only the owned room light objects may be removed. No .blend is saved here.
    """
    validate_lighting(lighting)
    previous = [o for o in scene.objects if o.type == 'LIGHT']
    if any(o.get('purpose') != 'fixed_room_light' for o in previous):
        raise RuntimeError('Unexpected non-room light; refusing to replace it')
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new('RoomWorld')
        scene.world = world
    # Blender 5.0 worlds always use nodes. Do not access deprecated use_nodes.
    if world.node_tree is None:
        raise RuntimeError('Expected a Blender 5.0 world node tree')
    background = next((n for n in world.node_tree.nodes if n.type == 'BACKGROUND'), None)
    if background is None:
        raise RuntimeError('Expected World Background node')
    if world.animation_data or world.node_tree.animation_data:
        raise RuntimeError('Animated world is outside the lighting fixture')
    for obj in previous:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data.users == 0:
            bpy.data.lights.remove(data)
    scene.render.engine = lighting['engine']
    background.inputs['Color'].default_value = (1., 1., 1., 1.)
    background.inputs['Strength'].default_value = lighting['world_strength']
    for index, pos in enumerate(lighting['positions_m'], 1):
        name = f'Room.Light{index:02d}'
        data = bpy.data.lights.new(name, 'AREA')
        data.energy = lighting['area_power_w']
        data.shape = 'DISK'
        data.size = lighting['area_size_m']
        data.color = (1., 1., 1.)
        data.normalize = True
        data.use_temperature = False
        data.use_shadow = True
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = pos
        obj.rotation_euler = (0., 0., 0.)
        obj['purpose'] = 'fixed_room_light'
        obj.hide_select = True
        obj.lock_location = obj.lock_rotation = obj.lock_scale = (True, True, True)
    bpy.context.view_layer.update()
    return verify_lighting(bpy, scene, lighting)


def verify_lighting(bpy, scene, lighting):
    """Read actual settings without changing them; not an image-quality score."""
    validate_lighting(lighting)
    if scene.render.engine != lighting['engine']:
        raise RuntimeError('Lighting engine changed')
    lights = [o for o in scene.objects if o.type == 'LIGHT']
    if len(lights) != len(lighting['positions_m']):
        raise RuntimeError('Unexpected room light count')
    recorded = []
    for i, pos in enumerate(lighting['positions_m'], 1):
        obj = scene.objects.get(f'Room.Light{i:02d}')
        if obj is None or obj.type != 'LIGHT' or obj.get('purpose') != 'fixed_room_light':
            raise RuntimeError('Missing or unexpected room light')
        _static(obj)
        data = obj.data
        if data.animation_data or data.type != 'AREA' or data.shape != 'DISK':
            raise RuntimeError('Room light has changed type/animation')
        if (any(not _close(a,b) for a,b in zip(obj.location,pos))
                or any(abs(a)>1e-8 for a in obj.rotation_euler)
                or any(not _close(a,1.) for a in obj.scale)):
            raise RuntimeError('Room light placement or scale changed')
        if (not _close(data.energy,lighting['area_power_w'])
                or not _close(data.size,lighting['area_size_m'])
                or any(not _close(a,1.) for a in data.color)):
            raise RuntimeError('Room light energy, size or color changed')
        if not data.use_shadow or not data.normalize or data.use_temperature:
            raise RuntimeError('Room light shadow/normalization/color semantics changed')
        recorded.append({'name':obj.name, 'location_m':list(obj.location),
                         'power_w':data.energy, 'size_m':data.size,
                         'normalize':data.normalize, 'shadows':data.use_shadow,
                         'shadow_jitter':data.use_shadow_jitter})
    world = scene.world
    if world is None or world.node_tree is None:
        raise RuntimeError('Missing room world node tree')
    if world.animation_data or world.node_tree.animation_data:
        raise RuntimeError('Animated world is outside the lighting fixture')
    bg = next((n for n in world.node_tree.nodes if n.type == 'BACKGROUND'), None)
    if bg is None or not _close(bg.inputs['Strength'].default_value,lighting['world_strength']):
        raise RuntimeError('World illumination changed')
    if any(not _close(a,1.) for a in bg.inputs['Color'].default_value):
        raise RuntimeError('World color changed')
    return {'light_count':len(lights), 'lights':recorded,
            'world_strength':bg.inputs['Strength'].default_value}


def _close(a,b,tol=2e-6):
    return math.isfinite(float(a)) and abs(float(a)-float(b)) <= tol


def _static(obj):
    if obj.animation_data or obj.parent or obj.constraints or obj.modifiers:
        raise RuntimeError(f'Fixed room object changed behavior: {obj.name}')


def verify_stage_loaded(bpy,clip):
    """Read evaluated saved objects; never reset a body or camera from truth."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from kinematics import make_dancer
    spec=validate_stage(clip['stage']);scene=bpy.context.scene;rig=spec['capture_rig']
    if scene.render.engine!=spec['lighting']['engine']:
        raise RuntimeError('Room rendering engine changed')
    shell_checks=0
    for name,(center,size,kind) in room_objects(spec).items():
        obj=bpy.data.objects.get(name)
        if obj is None or obj.type!='MESH':raise RuntimeError(f'Missing room surface: {name}')
        _static(obj)
        if len(obj.data.vertices)!=8:raise RuntimeError(f'Changed room mesh: {name}')
        points=[obj.matrix_world@v.co for v in obj.data.vertices]
        actual=[tuple(min(p[a] for p in points) for a in range(3)),
                tuple(max(p[a] for p in points) for a in range(3))]
        expected=[[center[a]-size[a]/2 for a in range(3)],
                  [center[a]+size[a]/2 for a in range(3)]]
        if any(not _close(a,b) for ra,rb in zip(actual,expected) for a,b in zip(ra,rb)):
            raise RuntimeError(f'Changed room bounds: {name}')
        shell_checks+=1
    lighting_check=verify_lighting(bpy, scene, spec['lighting'])
    camera_error=0.
    for cs in rig['cameras']:
        cam=bpy.data.objects[cs['id']];data=cam.data
        if data.type!='PERSP' or data.sensor_fit!='HORIZONTAL' or data.dof.use_dof:
            raise RuntimeError('Camera does not use the ideal pinhole profile')
        expected=camera_matrix(cs)
        error=max(abs(a-b) for ar,br in zip(cam.matrix_world,expected) for a,b in zip(ar,br))
        camera_error=max(camera_error,error)
        if error>2e-6:raise RuntimeError('Room camera is not at its specified pose')
        for actual,wanted in ((data.lens,rig['lens_mm']),(data.sensor_width,rig['sensor_width_mm']),
                (data.sensor_height,rig['sensor_height_mm']),(data.shift_x,0.),(data.shift_y,0.),
                (data.clip_start,rig['clip_m'][0]),(data.clip_end,rig['clip_m'][1])):
            if not _close(actual,wanted):raise RuntimeError('Room camera intrinsics changed')
    # The exporter uses an inspector-specific render size. Temporarily select the
    # declared sensor resolution for this projection audit, then restore it.
    old=(scene.render.resolution_x,scene.render.resolution_y,scene.frame_current)
    scene.render.resolution_x,scene.render.resolution_y=rig['resolution']
    w,h=rig['resolution'];body=make_dancer();max_error=0.;count=0
    try:
        for ordinal,frame in enumerate(clip['frames'],1):
            scene.frame_set(frame['frame']);bpy.context.view_layer.update()
            for person in frame['people']:
                points,_=body.forward(person['local_rotations'],person['root_position'])
                for cs in rig['cameras']:
                    cam=bpy.data.objects[cs['id']]
                    for point in points.values():
                        u,v,depth=project(point,cs,rig)
                        native=world_to_camera_view(scene,cam,Vector(point))
                        error=math.hypot(u-native.x*w,v-(1-native.y)*h)
                        if not math.isfinite(error) or error>0.002:
                            raise RuntimeError(f'Perspective projection differs by {error} px')
                        max_error=max(max_error,error);count+=1
            if ordinal==1 or ordinal%12==0 or ordinal==len(clip['frames']):
                print(f'BOX_STAGE_CAMERA_CHECK {ordinal}/{len(clip["frames"])}',flush=True)
    finally:
        scene.render.resolution_x,scene.render.resolution_y=old[:2]
        scene.frame_set(old[2]);bpy.context.view_layer.update()
    return {'status':'BOX_STAGE_NATIVE_VERIFIED','room_surfaces_checked':shell_checks,
            'room_lights_checked':lighting_check['light_count'],
            'lighting_check':lighting_check,'maximum_camera_pose_component_error':camera_error,
            'perspective_projection_checks':count,'maximum_projection_error_px':max_error,
            'projection_tolerance_px':0.002,
            'limitations':['Native geometry/settings checked, not a rendered illumination experiment',
                           'No perspective capture labels or training samples exported']}
