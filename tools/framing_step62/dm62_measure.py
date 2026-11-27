"""Geometry qualification and exact per-view evidence for partial/empty framing."""
from __future__ import annotations
from dm62_common import *
from dm62_domain import measure_domain,check_design


def geometry(root,data,modules,f):
    ev=modules['dm60_common'].load_frame(root,data,modules,f)
    return ev,modules['dm54_geometry'].world_geometry(ev,ev['registry'])


def qualification(root,data,modules):
    b=request_bundle(root,modules);rows=[]
    for f in PATH_FRAMES:
        _,ge=geometry(root,data,modules,f)
        cal=modules['capture_core'].calibration(modules['capture_cameras'].planned_signature(b,data['frames'][f]['source'],CAMERA))
        rows.append({'source_frame':f,'time_seconds':data['frames'][f]['truth']['time_seconds'],'domain':measure_domain(ge,cal)})
    check_design([r for r in rows if r['source_frame'] in FRAMES],design())
    clearance=modules['capture_cameras'].sampled_clearance(b,[b['clip']['frames'][f-1] for f in PATH_FRAMES])
    return {'schema':'dancemotion.step62.planned_domain.v1','status':'COPIED_MESH_FRAMING_QUALIFIED','sampled_path':rows,
            'camera_request_sha256':sha(safe(HERE,'camera_request.json')),'design':design(),'clearance':clearance,
            'new_native_rgb_rendered':False,'scope':'25 saved mesh instants; four intended RGB captures; no continuous sweep or image inference'}


def verify_batch(root,data,modules,bundle=None):
    core=modules['capture_core'];rel='data/'+CAPTURE+'/annotations.json';ann=read(root,rel)
    require(read(root,REQUEST)==request() and read(root,SCHEDULE)==work_request(root),'Capture requests changed')
    require(ann['selected_source_frames']==list(FRAMES) and ann['camera_order']==[CAMERA],'Wrong capture frame/camera inventory')
    require(ann['camera_request_file']==REQUEST and ann['schedule_file']==SCHEDULE,'Detached request')
    if bundle is None:bundle=core.bind_inputs(root,INSPECTION,schedule_file=SCHEDULE,camera_request_file=REQUEST)
    result=core.verify_annotations(root,ann,bundle);saved=read(root,'data/'+CAPTURE+'/report.json')
    require(all(saved.get(k)==v for k,v in result.items()),'Capture report differs')
    require(saved['annotations_sha256']==sha(safe(root,rel)),'Capture annotation hash differs')
    raw=core.preview_html(ann)
    require(ann['preview']=={'path':'renders/'+CAPTURE+'/index.html','sha256':digest(raw)} and safe(root,ann['preview']['path']).read_bytes()==raw,'Capture preview differs')
    require(ann['render_settings']==data['render_settings'],'Appearance changed')
    require(ann['recording_instances']==read(root,BASE)['recording_instances'],'Recorded body provenance changed')
    rows=ann['native_checks']['camera_addition']['samples'];require([r['source_frame'] for r in rows]==list(PATH_FRAMES),'Incomplete native path audit')
    for r in rows:
        ref=data['frames'][r['source_frame']]['native']
        require(r['original_snapshot']==ref['original_snapshot'] and r['materials']==ref['materials'],'Scene changed while camera turned')
    return ann,result


def measured(root,data,modules,ann,progress=False):
    io=modules['dm55_io'];session=next(iter(data['catalog'].supervision['sessions']));stream=io.object_id('stream',[session,CAMERA])
    for f,image in zip(FRAMES,ann['images']):
        require(image['source_frame']==f and image['camera_id']==CAMERA,'Wrong measurement image')
        frame=data['frames'][f];cal=ann['camera_samples'][str(f)][CAMERA];ev,ge=geometry(root,data,modules,f)
        snap=modules['dm54_geometry'].snapshot_from_evidence(ev)
        require(snap==image['native_witness']['original_snapshot_before']==image['native_witness']['original_snapshot_after'],'Mesh evidence differs from rendered scene')
        vid=io.object_id('view',[frame['world_id'],CAMERA]);oid=io.object_id('obs',[stream,image['time_seconds'],image['file']['sha256']])
        view={'id':vid,'observation_id':oid,'camera_id':CAMERA,'camera':cal,'image':image}
        record=modules['dm59_measure'].measure_frame(frame,[view],ev,data['material_plan'],modules)
        domain=measure_domain(ge,cal)
        if progress:print(f'STEP62_CAMERA_DOMAIN frame={f} relation={domain["relation"]} current_RGB=True',flush=True)
        yield f,record,domain


def measure(root,data,modules,ann):
    samples=[];domains=[]
    for f,record,domain in measured(root,data,modules,ann,True):
        rel=WORK+f'/evidence_{f:06d}.json';publish(safe(root,rel,False),record);old=data['mesh_records'][f]
        samples.append({'source_frame':f,'time_seconds':record['time_seconds'],'evidence_file':rel,'evidence_sha256':sha(safe(root,rel)),
                        'mesh_file':old['mesh_file'],'mesh_sha256':old['mesh_sha256']})
        domains.append({'source_frame':f,'time_seconds':record['time_seconds'],'domain':domain})
    check_design(domains,design())
    doc={'schema':'dancemotion.step62.framing_measurements.v1','samples':samples,'framing':domains,
         'complete_targets_retained':True,'new_joint_queries':len(FRAMES)*64,'new_surface_queries':len(FRAMES)*len(data['material_plan']['samples']),
         'new_RGB_images':len(FRAMES),'native_mesh_extractions':0,'image_input_missing':False}
    publish(safe(root,WORK+'/measurements.json',False),doc);return doc


def recheck_measurements(root,data,modules,ann):
    doc=read(root,WORK+'/measurements.json');require([r['source_frame'] for r in doc['samples']]==list(FRAMES),'Missing measurement sample')
    domains=[]
    for i,(f,record,domain) in enumerate(measured(root,data,modules,ann)):
        r=doc['samples'][i];old=data['mesh_records'][f];rel=WORK+f'/evidence_{f:06d}.json'
        require(r=={'source_frame':f,'time_seconds':record['time_seconds'],'evidence_file':rel,'evidence_sha256':sha(safe(root,rel)),
                    'mesh_file':old['mesh_file'],'mesh_sha256':old['mesh_sha256']},'Changed evidence binding')
        modules['dm54_geometry'].close_records(read(root,rel),record)
        domains.append({'source_frame':f,'time_seconds':record['time_seconds'],'domain':domain})
        print(f'STEP62_DOMAIN_AND_RAY_RECHECK {i+1}/{len(FRAMES)} frame={f}',flush=True)
    check_design(domains,design());require(doc['framing']==domains,'Changed mesh/frustum result')
    require(doc=={'schema':'dancemotion.step62.framing_measurements.v1','samples':doc['samples'],'framing':domains,
                  'complete_targets_retained':True,'new_joint_queries':len(FRAMES)*64,'new_surface_queries':len(FRAMES)*len(data['material_plan']['samples']),
                  'new_RGB_images':len(FRAMES),'native_mesh_extractions':0,'image_input_missing':False},'Changed measurement scope')
    return doc
