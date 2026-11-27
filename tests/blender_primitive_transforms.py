"""Native regression probe for the Step 33 body-primitive precision repair.

Run in a fresh background Blender, NOT the normal Python test suite:
  blender --factory-startup --disable-autoexec -b --python-exit-code 1 \
    --python tests/blender_primitive_transforms.py -- data/phrase_step33.json

Uses the production set_actor/audit_actor for an isolated capsule. Tests direct
construction, native keyframes, save/reopen, and deliberate mismatch rejection.
This is not a full-scene acceptance test; export the entire clip afterwards.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def probe_cases(clip):
    from kinematics import make_dancer
    from scene_contract import select_frames
    frames = {f['frame']: f for f in select_frames(clip)}
    if not all(n in frames for n in (109,110,111)):
        raise ValueError('Regression source must include samples 109, 110 and 111')
    cases=[];rig=make_dancer()
    for number in (110,109,111):
        people={p['id']:p for p in frames[number]['people']}
        if 'dancer_001' not in people:
            raise ValueError('Regression source lacks dancer_001')
        p=people['dancer_001']
        pos,_=rig.forward(p['local_rotations'],p['root_position'])
        for a,b in (('neck','head'),('thoracic','chest'),('left_shoulder','left_elbow')):
            cases.append((f'source:{number}:dancer_001:{a}->{b}',pos[a],pos[b]))
    for axis in range(3):
        for sign in (-1,1):
            a=(4.,-1.2,1.7);b=list(a);b[axis]+=sign*.18
            cases.append((f'axis:{axis}:{sign}',a,tuple(b)))
    for dz in (-.18,.18):
        for epsilon in (1e-9,1e-5,1e-4):
            for angle in (0.,math.pi/4,math.pi/2,math.pi):
                a=(4.,-1.2,1.7)
                b=(a[0]+epsilon*math.cos(angle),a[1]+epsilon*math.sin(angle),a[2]+dz)
                cases.append((f'near_vertical:{dz}:{epsilon}:{angle}',a,b))
    return cases


def main():
    import bpy
    from mathutils import Vector
    from body_geometry import Capsule
    from render_scene import material, sphere, rod, set_actor, audit_actor, owned_path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output-name',default='step33_transform_probe')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    from scene_contract import require_name
    name=require_name(args.output_name,'Probe output name')
    source=args.source.expanduser().resolve();source.relative_to(ROOT)
    raw=source.read_bytes();clip=json.loads(raw)
    report=owned_path(Path('data')/(name+'_report.json'))
    if report.exists():raise ValueError(f'Refusing to overwrite {report}')
    cases=probe_cases(clip)
    capsule=Capsule('probe','a','b',.045)
    color=material('ProbeMaterial',(.25,.5,.8))
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    objects=(sphere('segment_probe.start',capsule.radius,color),
             sphere('segment_probe.end',capsule.radius,color),
             rod('segment_probe.body',capsule.radius,color))
    names=tuple(o.name for o in objects)
    parts={capsule.name:objects};surface={'shoes':{}}
    scene=bpy.context.scene
    # Measure the actual old native operation on the captured numerical case.
    _,a,b=cases[0];av,bv=Vector(a),Vector(b);body=objects[2]
    body.location=(av+bv)/2;body.rotation_mode='QUATERNION'
    body.rotation_quaternion=(bv-av).to_track_quat('Z','Y')
    body.scale=(capsule.radius,capsule.radius,(bv-av).length)
    bpy.context.view_layer.update()
    m=body.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world
    legacy_error=max(math.dist(m@Vector((0.,0.,s)),p) for s,p in ((-.5,a),(.5,b)))
    print(f'LEGACY_SEGMENT_ENDPOINT_ERROR {legacy_error:.17g} m',flush=True)
    direct_max=0.
    for frame,(label,a,b) in enumerate(cases,1):
        scene.frame_set(frame)
        set_actor(parts,{'a':a,'b':b},surface,(capsule,))
        for obj in objects:
            for path in ('location','scale',
                         'rotation_quaternion' if obj.rotation_mode=='QUATERNION' else 'rotation_euler'):
                obj.keyframe_insert(data_path=path,frame=frame)
        bpy.context.view_layer.update()
        try:
            metrics=audit_actor(parts,{'a':a,'b':b},surface,(capsule,),bpy.context.evaluated_depsgraph_get())
        except RuntimeError as error:
            raise RuntimeError(f'Probe direct {label}: {error}') from error
        direct_max=max(direct_max,metrics['max_body_transform_error_m'])
    scene.frame_start=1;scene.frame_end=len(cases);scene.frame_set(1)
    print(f'PRIMITIVE_PROBE_DIRECT_PASS cases={len(cases)} max={direct_max:.12g} m',flush=True)
    with tempfile.TemporaryDirectory(prefix='primitive-probe-',dir=ROOT/'data') as tmp:
        path=Path(tmp)/'probe.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(path),check_existing=False)
        del parts,objects,body,scene
        bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
        parts={capsule.name:tuple(bpy.data.objects[n] for n in names)}
        readback_max=0.
        # Never call set_actor while checking the reopened animation.
        for frame,(label,a,b) in enumerate(cases,1):
            bpy.context.scene.frame_set(frame);bpy.context.view_layer.update()
            try:
                metrics=audit_actor(parts,{'a':a,'b':b},surface,(capsule,),bpy.context.evaluated_depsgraph_get())
            except RuntimeError as error:
                raise RuntimeError(f'Probe reopened {label}: {error}') from error
            readback_max=max(readback_max,metrics['max_body_transform_error_m'])
        body=bpy.data.objects[names[2]]
        body.location.x+=.001
        body.keyframe_insert(data_path='location',frame=len(cases))
        bpy.context.scene.frame_set(1)
        bpy.context.scene.frame_set(len(cases))
        bpy.context.view_layer.update()
        corruption_rejected=False
        try:
            audit_actor(parts,{'a':cases[-1][1],'b':cases[-1][2]},surface,
                        (capsule,),bpy.context.evaluated_depsgraph_get())
        except RuntimeError:
            corruption_rejected=True
        if not corruption_rejected:raise RuntimeError('Auditor accepted a deliberately shifted body')
    if source.read_bytes()!=raw:raise RuntimeError('Source changed during native probe')
    result={'status':'PRIMITIVE_TRANSFORM_NATIVE_VERIFIED','blender_version':bpy.app.version_string,
            'source':str(source.relative_to(ROOT)),'source_sha256':hashlib.sha256(raw).hexdigest(),
            'case_count':len(cases),'legacy_first_case_endpoint_error_m':legacy_error,
            'maximum_direct_body_error_m':direct_max,'maximum_reopened_body_error_m':readback_max,
            'audit_tolerance_m':1e-6,'deliberate_1mm_shift_rejected':corruption_rejected,
            'verified_after_save_and_reopen':True,
            'limitations':['Isolated primitive regression, not full-scene or GUI acceptance',
                           'Canonical source and existing scenes are unchanged']}
    with report.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print('PRIMITIVE_TRANSFORM_NATIVE_VERIFIED',flush=True)
    print(f'Cases: {len(cases)} | Direct maximum: {direct_max:.12g} m | Readback maximum: {readback_max:.12g} m',flush=True)
    print('Report:',report,flush=True)


if __name__=='__main__':main()
