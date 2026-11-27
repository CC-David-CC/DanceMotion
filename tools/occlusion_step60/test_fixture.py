"""CONSTRUCTED native-camera/RGB witnesses for tests only; never measured imagery."""
from __future__ import annotations
import copy, shutil, struct, zlib
from dm60_common import *


def copy_inputs(root, dest):
    for rel,h in read(HERE,'checkpoint.json')['files'].items():
        p=safe(dest,rel,False);p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(safe(root,rel),p)
        require(sha(p)==h,'Fixture copy differs')


def png(i):
    def chunk(tag,b):return struct.pack('>I',len(b))+tag+b+struct.pack('>I',zlib.crc32(tag+b)&0xffffffff)
    rgb=bytes([40+i*30,70,100])
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1280,720,8,2,0,0,0))+chunk(b'IDAT',zlib.compress((b'\0'+rgb*1280)*720))+chunk(b'IEND',b'')


def bundle(root, modules):
    from inspection_scene import plan_scene
    from dm60_plan import request_bundle
    b=request_bundle(root,None,modules)
    b.update({'blend_relative':b['report']['blend_file'],'plan':plan_scene(b['clip']),'recording':{},
              'schedule_file':None,'camera_request_file':REQUEST,'lighting_request_file':None,'capture_lighting':None,
              'capture_schedule':modules['capture_schedule'].build_schedule(b['selected'],100,camera_order=[CAMERA])})
    for rel in (b['source_relative'],REQUEST,camera_request()['baseline_annotations']):
        b['input_sha256'][rel]=sha(safe(root,rel))
    return b


def construct(root, modules):
    c=modules['capture_core'];cams=modules['capture_cameras'];b=bundle(root,modules)
    old=read(root,'data/capture_step57_smoke/annotations.json')
    m=c.dataset_header(b,CAPTURE);m['render_settings']=copy.deepcopy(old['render_settings'])
    m['native_checks']=copy.deepcopy(old['native_checks'])
    audit=m['native_checks']['camera_addition'];audit['added_camera_names']=[CAMERA]
    for r in audit['samples']:
        frame=b['clip']['frames'][r['source_frame']-1]
        sig=cams.planned_signature(b,frame,CAMERA)
        # Emulate float32 matrix storage, not actual bpy execution.
        sig['matrix_world']=[[struct.unpack('f',struct.pack('f',v))[0] for v in row] for row in sig['matrix_world']]
        r['sampled_cameras']={CAMERA:c.calibration(sig)}
    samples={r['source_frame']:r for r in audit['samples']}
    for folder in ('data/'+CAPTURE,'renders/'+CAPTURE):safe(root,folder,False).mkdir(parents=True,exist_ok=False)
    for i,frame in enumerate(m['frames']):
        f=frame['source_frame'];r=samples[f];cal=copy.deepcopy(r['sampled_cameras'][CAMERA])
        m['camera_samples'][str(f)]={CAMERA:cal}
        path=c.image_relative(CAPTURE,CAMERA,f,camera_order=[CAMERA]);publish(safe(root,path,False),png(i))
        px={p['id']:{j:c.project(xyz,cal)['pixel_xy'] for j,xyz in p['joints_world_m'].items()} for p in frame['people']}
        w={'active_camera':CAMERA,'source_frame':f,'frame_subframe':0.,'camera_signature':cal['native_signature'],
           'scene_snapshot_before':'e'*64,'scene_snapshot_after':'e'*64,'projected_joint_pixels':px,
           'original_snapshot_before':copy.deepcopy(r['original_snapshot']), 'original_snapshot_after':copy.deepcopy(r['original_snapshot']),
           'materials_before':copy.deepcopy(r['materials']),'materials_after':copy.deepcopy(r['materials'])}
        m['images'].append({'source_frame':f,'time_seconds':frame['time_seconds'],'camera_id':CAMERA,'path':path,
                           'file':c.png_info(safe(root,path),[1280,720]),'people':c.expected_image_people(frame,cal),'native_witness':w})
    # The three-time geometry/room audits have the original required scope.
    m['native_checks']['frame_geometry']=[{'source_frame':f,'geometry':copy.deepcopy(samples[f]['geometry'])} for f in FRAMES]
    m['native_checks']['room']['perspective_projection_checks']=3*2*4*32
    p='renders/'+CAPTURE+'/index.html';raw=c.preview_html(m);publish(safe(root,p,False),raw)
    m['preview']={'path':p,'sha256':digest(raw)}
    rel='data/'+CAPTURE+'/annotations.json';c.publish(safe(root,rel,False),m)
    result=c.verify_annotations(root,m,b)
    result.update({'annotations_file':rel,'annotations_sha256':sha(safe(root,rel)),'preview':m['preview'],
                   'reverification_scope':'CONSTRUCTED test witnesses and solid PNGs. NOT native Step60 capture.'})
    publish(safe(root,'data/'+CAPTURE+'/report.json',False),result)
    return b,m
