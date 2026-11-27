"""Read-only capture recomputation and reference-union verification."""
from __future__ import annotations
import argparse
from pathlib import Path
from dm58_common import *
from dm58_index import joined_catalog, check_catalog
from dm58_review import render_page


def verify_batch(root, modules, bundle=None):
    core=modules['capture_core'];annrel='data/'+CAPTURE+'/annotations.json';manifest=read(root,annrel)
    if bundle is None:
        bundle=core.bind_inputs(root,INSPECTION,schedule_file=SCHEDULE,camera_request_file=REQUEST)
    result=core.verify_annotations(root,manifest,bundle)
    saved=read(root,'data/'+CAPTURE+'/report.json')
    require(all(saved.get(k)==v for k,v in result.items()),'Native capture report differs from recheck')
    require(saved['annotations_sha256']==sha(safe(root,annrel)),'Detached capture report')
    preview=manifest['preview']
    require(preview['path']=='renders/'+CAPTURE+'/index.html','Wrong batch preview path')
    raw=core.preview_html(manifest)
    require(safe(root,preview['path']).read_bytes()==raw and preview['sha256']==digest(raw),'Batch preview changed')
    smoke=read(root,SMOKE);base=read(root,BASE)
    require(manifest['render_settings']==smoke['render_settings']==base['render_settings'],'Render/lighting profile changed')
    old_samples={x['source_frame']:x for x in smoke['native_checks']['camera_addition']['samples']}
    new_samples={x['source_frame']:x for x in manifest['native_checks']['camera_addition']['samples']}
    require(set(old_samples)==set(new_samples)==set(FRAMES),'Path qualification coverage changed')
    for frame, old in old_samples.items():
        new=new_samples[frame]
        require(old['time_seconds']==new['time_seconds'] and old['original_snapshot']==new['original_snapshot']
                and old['materials']==new['materials'], 'Original scene or material evidence changed across batches')
        modules['capture_cameras'].check_signature(new['sampled_cameras'][CAMERA]['native_signature'],
                                                  old['sampled_cameras'][CAMERA]['native_signature'])
    require(manifest['recording_instances']==smoke['recording_instances']==base['recording_instances'],'Source provenance changed')
    return result


def verify(root, write=True):
    package_check();checkpoint(root)
    from dm58_install import state
    require(state(root)=='after','Migration not installed')
    modules=bind(root)
    require(read(root,SCHEDULE)==work_request(root),'Work plan changed')
    require(read(root,WORK+'/plan.json')==plan(root),'Step58 plan changed')
    result=verify_batch(root,modules)
    catalog=joined_catalog(root,modules);counts,trace=check_catalog(root,catalog,modules)
    expected={'observations':catalog.observations,'supervision':catalog.supervision,
              'artifacts':{'schema':'dancemotion.artifact_registry.v1','items':catalog.assets},'reader_trace':trace}
    for name,value in expected.items():require(read(root,WORK+'/'+name+'.json')==value,'Changed reference index: '+name)
    require(safe(root,VIEW+'/index.html').read_bytes()==render_page(catalog,root,modules,trace),'Review source changed')
    require(safe(root,VIEW+'/review.js').read_bytes()==safe(HERE,'review.js').read_bytes(),'Review code changed')
    checkpoint(root)
    outputs={rel:sha(safe(root,rel)) for rel in [SCHEDULE,WORK+'/plan.json',VIEW+'/index.html',VIEW+'/review.js',
        *[WORK+'/'+name+'.json' for name in expected],'data/'+CAPTURE+'/annotations.json','data/'+CAPTURE+'/report.json']}
    report={'schema':'dancemotion.step58.sequence_composition.v1','status':'MOVING_CAMERA_SEQUENCE_VERIFIED',
        'counts':counts,'missing_batch_verification':result,'output_sha256':outputs,'prior_artifacts_unchanged':True,
        'reuse':'100 original fixed images + 3 original mobile images; new batch covers only the missing 22 times.',
        'camera_request_sha256':sha(safe(root,REQUEST)),'geometry_tolerance_m':1e-6,'projection_tolerance_px':.002,
        'original_blend_saved':False,'physics_steps':0,'animation_rebuilt':False,'learned_inference':False,
        'limitations':['25 saved states, not continuous-time camera collision certification.',
        'A prescribed synthetic camera path, not estimated camera motion or a physical mount model.',
        'Geometric projections only; first-surface labels are not measured.',
        'Two accepted performances; no new choreography or physical qualification.',
        'Playback smoothness, wall-clock throughput and visual acceptance require local inspection.']}
    if write:publish(safe(root,WORK+'/report.json',False),report)
    else:require(read(root,WORK+'/report.json')==report,'Saved Step58 result changed')
    print('MOVING_CAMERA_SEQUENCE_VERIFIED',flush=True)
    print('Images: 125 | 22 new + 103 reused | Streams: 5 | Samples: 25 | Projections: 8000',flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--check-only',action='store_true');a=p.parse_args()
    verify(Path(a.project).expanduser().resolve(),not a.check_only)
