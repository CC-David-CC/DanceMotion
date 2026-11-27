"""Constructed missing-frame capture witnesses. Never native rendering evidence.

Real accepted frames, fixed images, and Step57's sampled camera audit are retained.
The missing RGB files are generated solid-color PNGs. Per-image native witnesses
are constructed specifically for contract tests, not labeled as measured results.
"""
from __future__ import annotations
import copy, shutil, struct, tempfile, zlib
from pathlib import Path
from dm58_common import *


def png(index):
    def chunk(k,b):return struct.pack('>I',len(b))+k+b+struct.pack('>I',zlib.crc32(k+b)&0xffffffff)
    color=bytes([20+index*3,60+index,100+index*2])
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1280,720,8,2,0,0,0))+chunk(b'IDAT',zlib.compress((b'\0'+color*1280)*720))+chunk(b'IEND',b'')


def copy_inputs(root,dest):
    files=read(HERE,'checkpoint.json')['files']
    for rel in set(files)|set(read(HERE,'migration.json')['files']):
        p=dest/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(safe(root,rel),p)


def make_bundle(root,modules):
    c=modules['capture_core'];cams=modules['capture_cameras'];sched=modules['capture_schedule']
    report=read(root,INSPECTION);clip=read(root,report['source_manifest']);base=read(root,BASE)
    from inspection_scene import plan_scene
    b={'root':root,'report':report,'report_relative':INSPECTION,'clip':clip,
       'selected':[clip['frames'][f-1] for f in MISSING_FRAMES], 'source_relative':report['source_manifest'],
       'blend_relative':report['blend_file'],'plan':plan_scene(clip),'recording':{},'schedule_file':SCHEDULE,
       'lighting_request_file':None,'capture_lighting':None,'camera_request_file':REQUEST,
       'input_sha256':{r:sha(safe(root,r)) for r in [INSPECTION,report['source_manifest'],BASE,REQUEST,SCHEDULE]}}
    b['camera_request']=cams.validate_request(read(root,REQUEST),b)
    b['capture_schedule']=sched.build_schedule(b['selected'],100,camera_order=[CAMERA])
    return b


def construct_capture(root,modules):
    c=modules['capture_core'];b=make_bundle(root,modules);old=read(root,SMOKE)
    m=c.dataset_header(b,CAPTURE);m['render_settings']=copy.deepcopy(old['render_settings']);m['native_checks']=copy.deepcopy(old['native_checks'])
    native={r['source_frame']:r for r in old['native_checks']['camera_addition']['samples']}
    m['native_checks']['frame_geometry']=[{'source_frame':f,'geometry':copy.deepcopy(native[f]['geometry'])} for f in MISSING_FRAMES]
    m['native_checks']['room']['perspective_projection_checks']=22*2*4*32
    m['native_checks']['inputs_unchanged']=True
    for folder in ('data/'+CAPTURE,'renders/'+CAPTURE):safe(root,folder,False).mkdir(parents=True,exist_ok=False)
    for i,frame in enumerate(m['frames']):
        f=frame['source_frame'];row=native[f];cal=copy.deepcopy(row['sampled_cameras'][CAMERA]);m['camera_samples'][str(f)]={CAMERA:cal}
        path=c.image_relative(CAPTURE,CAMERA,f,camera_order=[CAMERA]);publish(safe(root,path,False),png(i))
        pixels={p['id']:{j:c.project(xyz,cal)['pixel_xy'] for j,xyz in p['joints_world_m'].items()} for p in frame['people']}
        witness={'active_camera':CAMERA,'source_frame':f,'frame_subframe':0.,'camera_signature':cal['native_signature'],
                 'scene_snapshot_before':'e'*64,'scene_snapshot_after':'e'*64,'projected_joint_pixels':pixels,
                 'original_snapshot_before':copy.deepcopy(row['original_snapshot']),
                 'original_snapshot_after':copy.deepcopy(row['original_snapshot']),
                 'materials_before':copy.deepcopy(row['materials']),'materials_after':copy.deepcopy(row['materials'])}
        m['images'].append({'source_frame':f,'time_seconds':frame['time_seconds'],'camera_id':CAMERA,'path':path,
                            'file':c.png_info(safe(root,path),[1280,720]),'people':c.expected_image_people(frame,cal),'native_witness':witness})
    raw=c.preview_html(m);p='renders/'+CAPTURE+'/index.html';publish(safe(root,p,False),raw)
    m['preview']={'path':p,'sha256':digest(raw)}
    rel='data/'+CAPTURE+'/annotations.json';c.publish(safe(root,rel,False),m)
    result=c.verify_annotations(root,m,b)
    result.update({'annotations_sha256':sha(safe(root,rel)),'annotations_file':rel,'preview':m['preview'],
                   'native_geometry_audits':m['native_checks']['frame_geometry'],
                   'reverification_scope':'CONSTRUCTED test witnesses and test PNGs. Not native capture evidence.'})
    publish(safe(root,'data/'+CAPTURE+'/report.json',False),result)
    return b,m


def prepare(root,modules):
    safe(root,WORK,False).mkdir(parents=True,exist_ok=False);safe(root,VIEW,False).mkdir(parents=True,exist_ok=False)
    publish(safe(root,SCHEDULE,False),work_request(root));publish(safe(root,WORK+'/plan.json',False),plan(root))
    return construct_capture(root,modules)
