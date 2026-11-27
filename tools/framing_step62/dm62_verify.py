"""Read-only recomputation plus create-only publication of framing evidence."""
from __future__ import annotations
import argparse
from dm62_common import *
from dm62_measure import verify_batch,recheck_measurements,qualification
from dm62_catalog import catalog,check_reader


def verify(root,write=False,*,bundle=None):
    package_check();checkpoint(root)
    from dm62_install import state
    require(state(root)=='after','Expected checked framing migration')
    for rel in (WORK+'/failure.json','data/'+CAPTURE+'/failure.json'):
        require(not safe(root,rel,False).exists(),'Failed output cannot be relabeled success')
    modules=bind(root);data=accepted(root,modules)
    planned=qualification(root,data,modules)
    require(read(root,WORK+'/qualification.json')==planned,'Changed planned framing evidence')
    ann,capture=verify_batch(root,data,modules,bundle)
    measurements=recheck_measurements(root,data,modules,ann)
    cat=catalog(root,data,modules);counts,trace=check_reader(root,cat,data,modules,measurements)
    docs={'observations':cat.observations,'supervision':cat.supervision,'artifacts':{'schema':'dancemotion.artifact_registry.v1','items':cat.assets},
          'reader_trace':{'schema':'dancemotion.step62.reader_trace.v1','packets':trace}}
    for name,obj in docs.items():
        rel=WORK+'/'+name+'.json'
        if write:publish(safe(root,rel,False),obj)
        else:require(read(root,rel)==obj,'Changed index/trace: '+rel)
    from dm62_review import render_page
    page=render_page(root,cat,data,modules,measurements,trace)
    for rel,raw in ((VIEW+'/index.html',page),(VIEW+'/review.js',safe(HERE,'review.js').read_bytes())):
        if write:publish(safe(root,rel,False),raw)
        else:require(safe(root,rel).read_bytes()==raw,'Changed review: '+rel)
    checkpoint(root)
    files={p.relative_to(root).as_posix():sha(safe(root,p.relative_to(root).as_posix())) for folder in (WORK,VIEW,'data/'+CAPTURE,'renders/'+CAPTURE)
           for p in safe(root,folder,False).rglob('*') if p.is_file() and p.relative_to(root).as_posix()!=WORK+'/report.json'}
    report={'schema':'dancemotion.step62.framing_verification.v1','status':'PARTIAL_EMPTY_VIEW_SMOKE_VERIFIED','counts':counts,
            'capture_verification':capture,'framing':measurements['framing'],'output_sha256':files,
            'source_replacements':list(read(HERE,'migration.json')['files']),'migration_receipt_sha256':sha(safe(root,RECEIPT)),
            'prior_artifacts_unchanged':True,'geometry_tolerance_m':1e-6,'projection_tolerance_px':.002,'surface_endpoint_tolerance_m':1e-7,
            'complete_world_targets_retained':True,'new_rgb_images':4,'physics_steps':0,'native_scene_saved':False,'learned_inference':False,
            'limitations':['Four newly rendered timestamps, not a completed continuous panning video.',
                'Camera-domain relation is geometric framing, not anatomical visibility or photometric detectability.',
                'No direct dancer triangles in the looking-away frustum does not exclude shadows or indirect cues.',
                'This capture broadens framing within the forward pinhole half-space; behind/on-focal targets remain rejected, not fabricated.',
                'Retained evaluated meshes are compared to native scene fingerprints; rays are recomputed with the inherited algorithm.',
                'Source scene still contains both dancers; no camera grouping or missing-view inference is learned.']}
    if write:publish(safe(root,WORK+'/report.json',False),report)
    else:require(read(root,WORK+'/report.json')==report,'Report changed')
    print('PARTIAL_EMPTY_VIEW_SMOKE_VERIFIED',flush=True)
    print('Images: 20 | 4 new + 16 reused | Streams: 5 | Samples: 4 | Complete people per world: 2',flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--check-only',action='store_true');a=p.parse_args()
    verify(Path(a.project).expanduser().resolve(),not a.check_only)
