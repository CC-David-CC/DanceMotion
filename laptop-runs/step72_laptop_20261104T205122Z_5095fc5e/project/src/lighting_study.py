"""Render three lighting-only stills from an already verified native room scene.

Run through Blender 5.0.1. Does not bake animation, train, save a .blend, alter
existing source, or claim calibrated perspective annotations. Each rendered
variant gets a complete derived source JSON with only stage.lighting changed.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path:
    sys.path.insert(0, str(ROOT/'src'))
from box_stage import digest, publish_json, validate_stage
from scene_contract import require_name
from stage_lighting import PRESETS, lighting_spec


def require(value, message):
    if not value:
        raise ValueError(message)


def owned_path(relative: str | Path, root: Path | None = None) -> Path:
    root = ROOT if root is None else root
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, 'Expected project-relative path')
    p = root/rel
    for part in (p, *p.parents):
        if part == root:
            break
        require(not part.is_symlink(), f'Refusing symlink: {part}')
    p.resolve().relative_to(root.resolve())
    return p


def sha_file(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def fixed_source(clip: dict) -> dict:
    value = copy.deepcopy(clip)
    value['stage'].pop('lighting')
    return value


def variants(clip: dict) -> dict:
    validate_stage(clip['stage'])
    result = {}
    for name in PRESETS:
        value = copy.deepcopy(clip)
        value['stage']['lighting'] = lighting_spec(name)
        validate_stage(value['stage'])
        require(fixed_source(value) == fixed_source(clip), 'Non-lighting source changed')
        result[name] = value
    return result


def verify_provenance(report: dict, source_sha: str, blend_sha: str) -> None:
    require(report.get('schema') == 'dancemotion.inspection_scene.v1'
            and report.get('status') == 'INSPECTION_SCENE_VERIFIED',
            'Expected a completed native inspection report')
    require(report.get('verified_after_native_file_reopen') is True,
            'Report lacks native readback acceptance')
    require(report.get('box_stage', {}).get('native_checks', {}).get('status')
            == 'BOX_STAGE_NATIVE_VERIFIED', 'Report lacks box-stage native checks')
    require(report.get('source_sha256') == source_sha, 'Canonical source hash mismatch')
    require(report.get('blend_sha256') == blend_sha,
            'Saved scene differs from verified file; preserve it and use the original verified export')


def png_header(path: Path, expected_size: tuple[int, int]) -> dict:
    with path.open('rb') as stream:
        head = stream.read(33)
    require(len(head) == 33 and head[:8] == b'\x89PNG\r\n\x1a\n'
            and head[12:16] == b'IHDR', 'Missing/invalid rendered PNG header')
    width, height = struct.unpack('>II', head[16:24])
    require((width,height) == expected_size, 'Rendered PNG has unexpected dimensions')
    require(head[24] == 8 and head[25] == 2, 'Expected 8-bit RGB PNG')
    return {'width':width, 'height':height, 'bytes':path.stat().st_size,
            'sha256':sha_file(path)}


def nonlighting_snapshot(bpy, scene, size, *, object_names=None):
    """Hash evaluated mesh coordinates and all camera/other-object transforms.

    This is an invariance check at the selected sample, not re-certification of
    all animation frames. Original animation provenance comes from file hashes.
    """
    from inspection_scene import signature
    graph = bpy.context.evaluated_depsgraph_get()
    h = hashlib.sha256(); mesh_vertices = 0
    cameras = {}; object_count = 0
    objects = list(scene.objects)
    if object_names is not None:
        require(len(object_names) == len(set(object_names)), 'Duplicate snapshot object name')
        require(set(object_names) <= {o.name for o in objects}, 'Missing snapshot object')
        objects = [o for o in objects if o.name in set(object_names)]
    for obj in sorted(objects, key=lambda o:o.name):
        if obj.type == 'LIGHT':
            continue
        evaluated = obj.evaluated_get(graph)
        metadata = {'name':obj.name, 'type':obj.type, 'hide_render':obj.hide_render,
                    'matrix_world':[list(row) for row in evaluated.matrix_world]}
        if obj.type == 'CAMERA':
            cameras[obj.name] = signature(evaluated, size)
            metadata['camera'] = cameras[obj.name]
            metadata['dof'] = obj.data.dof.use_dof
        if obj.type == 'MESH':
            mesh = evaluated.to_mesh()
            try:
                metadata['material_names'] = [m.name if m else None for m in mesh.materials]
                metadata['vertex_count'] = len(mesh.vertices)
                metadata['polygons'] = [list(p.vertices) for p in mesh.polygons]
                h.update(json.dumps(metadata,sort_keys=True,allow_nan=False).encode())
                for vertex in mesh.vertices:
                    h.update(struct.pack('>ddd', *vertex.co))
                mesh_vertices += len(mesh.vertices)
            finally:
                evaluated.to_mesh_clear()
        else:
            h.update(json.dumps(metadata,sort_keys=True,allow_nan=False).encode())
        object_count += 1
    return {'sha256':h.hexdigest(), 'objects':object_count,
            'evaluated_mesh_vertices':mesh_vertices, 'cameras':cameras,
            'frame':scene.frame_current, 'subframe':scene.frame_subframe}


def color_settings(scene):
    return {'view_transform':scene.view_settings.view_transform,
            'look':scene.view_settings.look, 'exposure':scene.view_settings.exposure,
            'gamma':scene.view_settings.gamma,
            'display_device':scene.display_settings.display_device}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', default='data/box_stage_10_inspection_report.json')
    parser.add_argument('--camera', default='room_NE')
    parser.add_argument('--frame', type=int, default=37)
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--output-name', default='lighting_step32')
    argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    args = parser.parse_args(argv)
    name = require_name(args.output_name,'Output name')
    require(1 <= args.samples <= 1024, 'Render samples must be between 1 and 1024')
    report_path = owned_path(args.report)
    report = json.loads(report_path.read_bytes())
    source_path = owned_path(report['source_manifest'])
    blend_path = owned_path(report['blend_file'])
    source_sha, blend_sha = sha_file(source_path), sha_file(blend_path)
    verify_provenance(report,source_sha,blend_sha)
    clip = json.loads(source_path.read_bytes())
    proposed = variants(clip)
    rig = clip['stage']['capture_rig']
    require(args.camera in {c['id'] for c in rig['cameras']}, 'Choose a fixed recording camera')
    require(args.frame in {f['frame'] for f in clip['frames']}, 'Frame is not a source sample')
    data_dir, image_dir = owned_path('data/'+name), owned_path('renders/'+name)
    require(not data_dir.exists() and not image_dir.exists(), 'Output exists; use a fresh --output-name')
    import bpy
    from inspection_scene import signature
    from stage_scene import apply_lighting, verify_lighting
    require(bpy.app.version[:2] == (5,0), 'This native study targets Blender 5.0.x')
    started = time.perf_counter()
    print('LIGHTING_STUDY_LOAD_VERIFIED_SCENE',flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend_path),use_scripts=False,load_ui=False)
    scene = bpy.context.scene
    scene.frame_set(args.frame);bpy.context.view_layer.update()
    size = tuple(rig['resolution'])
    for cam in rig['cameras']:
        obj = scene.objects.get(cam['id'])
        require(obj is not None and obj.type == 'CAMERA', 'Missing recording camera')
        require(signature(obj,size) == report['fixed_cameras'][cam['id']],
                'Loaded recording camera differs from its verified report')
    verify_lighting(bpy, scene, clip['stage']['lighting'])
    scene.camera = scene.objects[args.camera]
    scene.render.resolution_x,scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x,scene.render.pixel_aspect_y = rig['pixel_aspect']
    scene.render.use_border = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.eevee.taa_render_samples = args.samples
    scene.eevee.shadow_ray_count = 4
    scene.eevee.shadow_step_count = 8
    require(scene.eevee.use_shadows, 'EEVEE shadow casting is disabled')
    frozen = nonlighting_snapshot(bpy,scene,size)
    colors = color_settings(scene)
    data_dir.mkdir(parents=True,exist_ok=False)
    image_dir.mkdir(parents=True,exist_ok=False)
    outputs = []
    for ordinal,(preset,value) in enumerate(proposed.items(),1):
        print(f'LIGHTING_STUDY_RENDER {ordinal}/{len(proposed)} {preset} frame={args.frame}',flush=True)
        source_out = data_dir/(preset+'.json')
        publish_json(source_out,value)
        lighting_check = apply_lighting(bpy,scene,value['stage']['lighting'])
        before = nonlighting_snapshot(bpy,scene,size)
        require(before == frozen, 'Lighting application changed geometry, cameras or source time')
        require(color_settings(scene) == colors, 'Color management changed between variants')
        image = image_dir/(preset+'.png')
        require(not image.exists(), 'Image output became occupied')
        scene.render.filepath = str(image)
        begin = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        elapsed = time.perf_counter()-begin
        require(nonlighting_snapshot(bpy,scene,size) == frozen,
                'Render changed the frozen geometry/camera/time state')
        verify_lighting(bpy,scene,value['stage']['lighting'])
        info = png_header(image,size)
        outputs.append({'preset':preset,'source':str(source_out.relative_to(ROOT)),
            'source_sha256':sha_file(source_out),'lighting':value['stage']['lighting'],
            'lighting_sha256':digest(value['stage']['lighting']),'native_lighting':lighting_check,
            'image':str(image.relative_to(ROOT)), 'image_integrity':info,
            'render_seconds':elapsed,'nonlighting_unchanged':True})
        print(f'LIGHTING_STUDY_IMAGE_SAVED {preset} {size[0]}x{size[1]}',flush=True)
    require(sha_file(source_path) == source_sha and sha_file(blend_path) == blend_sha,
            'An input file changed during the study')
    result = {'schema':'dancemotion.lighting_study.v1', 'status':'LIGHTING_STUDY_RENDERED',
        'source_manifest':str(source_path.relative_to(ROOT)),'source_sha256':source_sha,
        'verified_blend':str(blend_path.relative_to(ROOT)),'blend_sha256':blend_sha,
        'inspection_report':args.report,'inspection_report_sha256':sha_file(report_path),
        'camera':args.camera,'frame':args.frame,'time_seconds':(args.frame-1)/clip['fps'],
        'resolution':list(size),'blender_version':bpy.app.version_string,
        'render_settings':{'engine':scene.render.engine,'samples':args.samples,
                           'shadow_rays':scene.eevee.shadow_ray_count,
                           'shadow_steps':scene.eevee.shadow_step_count,
                           'color_management':colors},
        'nonlighting_snapshot':frozen, 'outputs':outputs,
        'elapsed_seconds':time.perf_counter()-started,
        'limitations':['Rendered stills, not new perspective annotations or a training dataset',
            'Image headers/hashes and lighting/state invariance checked, not image quality',
            'Only one source sample; no temporal illumination or shadow-flicker acceptance',
            'Single-soft versus single-small changes emitter size only at fixed total power',
            'Neutral comparison also changes number of lights, total power and World strength',
            'No physical calibration, indirect-light convergence or real-world lighting coverage established']}
    result_path=data_dir/'report.json';publish_json(result_path,result)
    print('LIGHTING_STUDY_RENDERED',flush=True)
    print('Images: 3 | Fixed recording camera:',args.camera,'| Source frame:',args.frame,flush=True)
    print('Report:',result_path,flush=True)
    print('Input JSON and .blend unchanged. Visual acceptance remains an operator check.',flush=True)


if __name__ == '__main__':
    main()
