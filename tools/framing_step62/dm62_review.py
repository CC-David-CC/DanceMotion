"""Reference-only four-instant review; camera domain is not image visibility."""
from __future__ import annotations
import json,os
from dm62_common import *


def render_page(root,cat,data,modules,measurements,trace):
    store=modules['dm55_io'].Store(root,cat.assets);frames=[];domains={r['source_frame']:r['domain'] for r in measurements['framing']}
    for f,label in zip(FRAMES,['Full framing','Partial framing','Looking away','Returned framing']):
        fr=data['frames'][f];views=[]
        for oid,row in cat.by_id.items():
            sup=cat.supervised(oid)
            if sup['world_sample']['source_frame']!=f:continue
            v=sup['view'];ev=store.resolve(v['surface_exposure_ref'])
            views.append({'observation_id':oid,'stream_id':row['stream_id'],'camera_id':v['source_camera_id'],
                          'image':os.path.relpath(cat.assets[row['image_asset_id']]['path'],VIEW).replace(os.sep,'/'),
                          'width':row['width'],'height':row['height'],'people':store.resolve(v['projected_labels_ref']),
                          'surface_samples':ev['surface_samples']})
        views.sort(key=lambda v:(v['camera_id']!=CAMERA,v['camera_id']))
        frames.append({'frame':f,'time_seconds':fr['truth']['time_seconds'],'world_sample_id':fr['world_id'],'label':label,
                       'views':views,'domain':domains[f],'complete_people':fr['truth']['people']})
    payload={'role':'PRIVILEGED_OPERATOR_DIAGNOSTIC_NOT_MODEL_INPUT','new_camera':CAMERA,'frames':frames,
             'camera_order':[v['camera_id'] for v in frames[0]['views']],'edges':data['edges'],'samples':data['material_plan']['samples'],'reader_trace':trace}
    raw=json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    return safe(HERE,'review.html').read_bytes().replace(b'__DATA__',raw.encode())
