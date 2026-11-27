"""Separate-process capture/index verification. No renderer or physics calls."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from dm57_common import *
from dm57_index import build,check_catalog
from dm57_review import render

def verify(root,write=True):
    package_check();checkpoint(root);modules=bind(root);c=modules['capture_core']
    annrel=f'data/{CAPTURE}/annotations.json';m=strict(safe(root,annrel).read_bytes())
    b=c.bind_inputs(root,REPORT,FRAMES,camera_request_file=REQUEST)
    result=c.verify_annotations(root,m,b)
    saved=strict(safe(root,f'data/{CAPTURE}/report.json').read_bytes())
    for k,v in result.items():require(saved.get(k)==v,'Shared capture report mismatch '+k)
    require(saved['annotations_sha256']==sha(safe(root,annrel)),'Shared report detached from annotations')
    require(strict(safe(root,REQUEST).read_bytes())==make_request(root),'Declared trajectory changed')
    expected_plan=make_plan(check_request_math(root,make_request(root),modules))
    require(strict(safe(root,WORK+'/plan.json').read_bytes())==expected_plan,'Capture plan changed')
    catalog=build(root,modules);counts=check_catalog(catalog,root,modules)
    for name,expected in [('observations',catalog.observations),('supervision',catalog.supervision),
                          ('artifacts',{'schema':'dancemotion.artifact_registry.v1','items':catalog.assets})]:
        actual=strict(safe(root,WORK+'/'+name+'.json').read_bytes());require(actual==expected,'Index source join changed: '+name)
    require(safe(root,VIEW+'/index.html').read_bytes()==render(catalog,root,modules),'Review page differs from actual observations')
    require(safe(root,VIEW+'/review.js').read_bytes()==(HERE/'review.js').read_bytes(),'Review code changed')
    source_hashes=dict(strict((HERE/'checkpoint.json').read_bytes())['files'])
    recheck(root,source_hashes)
    outputs={rel:sha(safe(root,rel)) for rel in (REQUEST,WORK+'/plan.json',WORK+'/observations.json',WORK+'/supervision.json',
                          WORK+'/artifacts.json',VIEW+'/index.html',VIEW+'/review.js',annrel,f'data/{CAPTURE}/report.json')}
    report={'status':'DECLARED_MOVING_CAMERA_SMOKE_VERIFIED','counts':counts,'capture':result,
            'inputs_unchanged':True,'original_blend_saved':False,'animation_rebuilt':False,'physics_steps':0,
            'fixed_camera_definitions_unchanged':True,'geometry_tolerance_m':1e-6,'projection_tolerance_px':.002,
            'output_sha256':outputs,'limitations':['Three rendered times only; no smooth video or GUI throughput acceptance.',
            '25 saved-sample camera-center/actor-box checks, not swept camera collision certification.',
            'Synthetic prescribed camera pose, not learned camera motion or camera-holder biomechanics.',
            'Geometric labels only; first surfaces not measured; no learned fusion or new motion qualification.']}
    if write:publish(safe(root,WORK+'/report.json',False),report)
    else:require(strict(safe(root,WORK+'/report.json').read_bytes())==report,'Saved Step57 report differs')
    print('DECLARED_MOVING_CAMERA_SMOKE_VERIFIED',flush=True)
    print('Images: 3 new + 12 reused | Streams: 5 | Shared world samples: 3 | New projections: 192',flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--check-only',action='store_true');a=p.parse_args()
    verify(Path(a.project).resolve(),not a.check_only)
