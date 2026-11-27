"""Constructed missing-camera RGB/native witnesses for tests, NEVER native results."""
from __future__ import annotations
import copy
import shutil
import struct
import zlib
from dm61_common import *


def copy_inputs(root, dest):
    """Independent copies: no cross-device hard links and no shared writable inode."""
    for rel, h in read(HERE, 'checkpoint.json')['files'].items():
        p = safe(dest, rel, False); p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe(root, rel), p)
        require(sha(p) == h, 'Fixture copy differs: ' + rel)


def png(index):
    def chunk(tag, b):
        return struct.pack('>I',len(b))+tag+b+struct.pack('>I',zlib.crc32(tag+b)&0xffffffff)
    rgb = bytes([20+index*3, 65+index, 110+index*2])
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1280,720,8,2,0,0,0))+
            chunk(b'IDAT',zlib.compress((b'\0'+rgb*1280)*720))+chunk(b'IEND',b''))


def bundle(root, modules):
    report = read(root, INSPECTION); clip = read(root, report['source_manifest'])
    from inspection_scene import plan_scene
    b = {'root':root,'report':report,'report_relative':INSPECTION,'clip':clip,
         'source_relative':report['source_manifest'],'blend_relative':report['blend_file'],
         'plan':plan_scene(clip),'recording':{},'selected':[clip['frames'][f-1] for f in MISSING_FRAMES],
         'schedule_file':SCHEDULE,'camera_request_file':REQUEST,'lighting_request_file':None,'capture_lighting':None,
         'input_sha256':{r:sha(safe(root,r)) for r in (INSPECTION,report['source_manifest'],BASE,REQUEST,SCHEDULE)}}
    b['camera_request'] = modules['capture_cameras'].validate_request(read(root, REQUEST), b)
    b['capture_schedule'] = modules['capture_schedule'].build_schedule(b['selected'],100,camera_order=[CAMERA])
    return b


def construct_capture(root, modules):
    c = modules['capture_core']; b = bundle(root, modules); old = read(root, SMOKE)
    m = c.dataset_header(b,CAPTURE);m['render_settings']=copy.deepcopy(old['render_settings'])
    m['native_checks']=copy.deepcopy(old['native_checks'])
    native={r['source_frame']:r for r in old['native_checks']['camera_addition']['samples']}
    m['native_checks']['frame_geometry']=[{'source_frame':f,'geometry':copy.deepcopy(native[f]['geometry'])} for f in MISSING_FRAMES]
    m['native_checks']['room']['perspective_projection_checks']=22*2*4*32
    m['native_checks']['inputs_unchanged']=True
    for folder in ('data/'+CAPTURE,'renders/'+CAPTURE):safe(root,folder,False).mkdir(parents=True,exist_ok=False)
    for i,frame in enumerate(m['frames']):
        f=frame['source_frame'];r=native[f];cal=copy.deepcopy(r['sampled_cameras'][CAMERA]);m['camera_samples'][str(f)]={CAMERA:cal}
        path=c.image_relative(CAPTURE,CAMERA,f,camera_order=[CAMERA]);publish(safe(root,path,False),png(i))
        px={p['id']:{j:c.project(xyz,cal)['pixel_xy'] for j,xyz in p['joints_world_m'].items()} for p in frame['people']}
        witness={'active_camera':CAMERA,'source_frame':f,'frame_subframe':0.,'camera_signature':cal['native_signature'],
                 'scene_snapshot_before':'e'*64,'scene_snapshot_after':'e'*64,'projected_joint_pixels':px,
                 'original_snapshot_before':copy.deepcopy(r['original_snapshot']),'original_snapshot_after':copy.deepcopy(r['original_snapshot']),
                 'materials_before':copy.deepcopy(r['materials']),'materials_after':copy.deepcopy(r['materials'])}
        m['images'].append({'source_frame':f,'time_seconds':frame['time_seconds'],'camera_id':CAMERA,'path':path,
                           'file':c.png_info(safe(root,path),[1280,720]),'people':c.expected_image_people(frame,cal),'native_witness':witness})
    raw=c.preview_html(m);p='renders/'+CAPTURE+'/index.html';publish(safe(root,p,False),raw)
    m['preview']={'path':p,'sha256':digest(raw)};rel='data/'+CAPTURE+'/annotations.json';c.publish(safe(root,rel,False),m)
    result=c.verify_annotations(root,m,b)
    result.update({'annotations_sha256':sha(safe(root,rel)),'annotations_file':rel,'preview':m['preview'],
                   'reverification_scope':'CONSTRUCTED test PNGs/per-image witnesses. NOT native Step61 rendering.'})
    publish(safe(root,'data/'+CAPTURE+'/report.json',False),result)
    return b,m


def prepare(root, modules):
    for folder in (WORK,VIEW):safe(root,folder,False).mkdir(parents=True,exist_ok=False)
    publish(safe(root,SCHEDULE,False),work_request(root));publish(safe(root,WORK+'/plan.json',False),plan(root))
    return construct_capture(root, modules)
