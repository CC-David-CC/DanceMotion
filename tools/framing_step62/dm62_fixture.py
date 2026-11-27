"""CONSTRUCTED new RGB/native witnesses. Not native Step62 rendering."""
from __future__ import annotations
import copy,shutil,struct,zlib
from dm62_common import *


def stage_inputs(root,dest):
    for rel in read(HERE,'checkpoint.json')['files']:
        p=safe(dest,rel,False);p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(safe(root,rel),p)
    # Fixture owns a complete, hash-correct migration receipt, never a substitute
    # for testing the real installer separately.
    spec=read(HERE,'migration.json');backup='data/source_backups/constructed-step62-test'
    for rel,item in spec['files'].items():
        p=safe(dest,backup+'/'+rel,False);p.parent.mkdir(parents=True,exist_ok=True);publish(p,safe(HERE,item['fixture']).read_bytes())
        safe(dest,rel).write_bytes(safe(HERE,item['payload']).read_bytes())
    publish(safe(dest,backup+'/migration.json',False),spec)
    publish(safe(dest,RECEIPT,False),{'status':'STEP62_FRAMING_CONTRACT_INSTALLED','migration':spec,'backup_directory':backup,
                                   'semantics':'CONSTRUCTED fixture installation receipt; installer is tested separately.'})


def png(i):
    def chunk(tag,b):return struct.pack('>I',len(b))+tag+b+struct.pack('>I',zlib.crc32(tag+b)&0xffffffff)
    rgb=bytes([40+i*30,70,100]);return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1280,720,8,2,0,0,0))+chunk(b'IDAT',zlib.compress((b'\0'+rgb*1280)*720))+chunk(b'IEND',b'')


def construct(root,modules):
    c=modules['capture_core'];cams=modules['capture_cameras']
    for folder in (WORK,VIEW):safe(root,folder,False).mkdir(parents=True,exist_ok=False)
    publish(safe(root,REQUEST,False),safe(HERE,'camera_request.json').read_bytes());publish(safe(root,SCHEDULE,False),work_request(root))
    b=request_bundle(root,modules);ann=c.dataset_header(b,CAPTURE);old=read(root,'data/capture_step57_smoke/annotations.json')
    ann['render_settings']=copy.deepcopy(old['render_settings']);ann['native_checks']=copy.deepcopy(old['native_checks'])
    audit=ann['native_checks']['camera_addition'];audit['added_camera_names']=[CAMERA]
    for row in audit['samples']:
        f=b['clip']['frames'][row['source_frame']-1];sig=cams.planned_signature(b,f,CAMERA)
        sig['matrix_world']=[[struct.unpack('f',struct.pack('f',x))[0] for x in r] for r in sig['matrix_world']]
        row['sampled_cameras']={CAMERA:c.calibration(sig)}
    samples={r['source_frame']:r for r in audit['samples']}
    for folder in ('data/'+CAPTURE,'renders/'+CAPTURE):safe(root,folder,False).mkdir(parents=True,exist_ok=False)
    for i,f in enumerate(ann['frames']):
        n=f['source_frame'];row=samples[n];cal=row['sampled_cameras'][CAMERA];ann['camera_samples'][str(n)]={CAMERA:copy.deepcopy(cal)}
        rel=c.image_relative(CAPTURE,CAMERA,n,camera_order=[CAMERA]);publish(safe(root,rel,False),png(i))
        pixels={p['id']:{j:c.project(xyz,cal)['pixel_xy'] for j,xyz in p['joints_world_m'].items()} for p in f['people']}
        witness={'active_camera':CAMERA,'source_frame':n,'frame_subframe':0.,'camera_signature':cal['native_signature'],
                 'scene_snapshot_before':'e'*64,'scene_snapshot_after':'e'*64,'projected_joint_pixels':pixels,
                 'original_snapshot_before':copy.deepcopy(row['original_snapshot']),'original_snapshot_after':copy.deepcopy(row['original_snapshot']),
                 'materials_before':copy.deepcopy(row['materials']),'materials_after':copy.deepcopy(row['materials'])}
        ann['images'].append({'source_frame':n,'time_seconds':f['time_seconds'],'camera_id':CAMERA,'path':rel,
                              'file':c.png_info(safe(root,rel),[1280,720]),'people':c.expected_image_people(f,cal),'native_witness':witness})
    ann['native_checks']['frame_geometry']=[{'source_frame':f,'geometry':copy.deepcopy(samples[f]['geometry'])} for f in FRAMES]
    ann['native_checks']['room']['perspective_projection_checks']=len(FRAMES)*2*4*32
    preview='renders/'+CAPTURE+'/index.html';raw=c.preview_html(ann);publish(safe(root,preview,False),raw);ann['preview']={'path':preview,'sha256':digest(raw)}
    rel='data/'+CAPTURE+'/annotations.json';c.publish(safe(root,rel,False),ann)
    report=c.verify_annotations(root,ann,b);report.update({'annotations_file':rel,'annotations_sha256':sha(safe(root,rel)),'preview':ann['preview'],
                              'scope_of_fixture':'CONSTRUCTED color PNGs and native witnesses; not Blender execution.'})
    publish(safe(root,'data/'+CAPTURE+'/report.json',False),report)
    return b,ann
