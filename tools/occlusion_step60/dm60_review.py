"""Three-time supervisor diagnostic, not a new renderer or observer input."""
from __future__ import annotations
import json, os
from dm60_common import *


def render_page(root, cat, data, modules):
    store=modules['dm55_io'].Store(root,cat.assets); material=data['material_plan'];frames=[]
    for f,label in zip(FRAMES,['Before overlap','During overlap','After overlap']):
        fr=data['frames'][f];views=[]
        for oid,row in cat.by_id.items():
            sup=cat.supervised(oid)
            if sup['world_sample']['source_frame']!=f:continue
            v=sup['view'];record=store.resolve(v['surface_exposure_ref'])
            image=cat.assets[row['image_asset_id']]['path']
            views.append({'observation_id':oid,'stream_id':row['stream_id'],'camera_id':v['source_camera_id'],
                          'image':os.path.relpath(image,VIEW).replace(os.sep,'/'),'width':row['width'],'height':row['height'],
                          'people':store.resolve(v['projected_labels_ref']),
                          'surface_samples':record['surface_samples'],
                          'complete_pose_target_ref':v['complete_pose_target_ref']})
        views.sort(key=lambda v:(v['camera_id']!=CAMERA,v['camera_id']))
        frames.append({'frame':f,'time_seconds':fr['truth']['time_seconds'],'label':label,
                       'world_sample_id':fr['world_id'],'views':views})
    payload={'role':'SUPERVISOR_DIAGNOSTIC_NOT_MODEL_INPUT','new_camera':CAMERA,'frames':frames,
             'samples':material['samples'],'witnesses':recipe()['witnesses'],'edges':data['edges'],
             'camera_order':[v['camera_id'] for v in frames[0]['views']]}
    raw=json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    return ('''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · Cross-person occlusion</title><style>
*{box-sizing:border-box}body{max-width:1700px;margin:auto;padding:20px;background:#101b24;color:#edf5fb;font:15px system-ui,sans-serif}h1{font-size:29px}p{max-width:1200px;line-height:1.5;overflow-wrap:anywhere}.muted{color:#b5c7d4}.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;background:#223440;padding:12px;margin:12px 0}.bar label{display:flex;gap:6px;align-items:center}button,select{font:inherit;padding:9px;border-radius:5px;max-width:100%}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:12px}article{background:#203340;border:1px solid #496373;padding:8px;border-radius:7px}header{display:flex;justify-content:space-between;gap:8px;margin-bottom:6px}.picture{position:relative;aspect-ratio:16/9;background:#0a121a}.picture img,.picture svg{position:absolute;inset:0;width:100%;height:100%}.picture svg{pointer-events:none}.picture circle{pointer-events:all;cursor:pointer}a{color:#a8ddff}#status{padding:14px;border-left:4px solid #72c6e8;background:#1d3243}#error{color:#ffb9ab}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:320px;overflow:auto;background:#0a141d;padding:12px}.table{overflow:auto}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-bottom:1px solid #496373}td{overflow-wrap:anywhere}.zero{border:2px dashed #d2a865;padding:22px}@media(max-width:600px){body{padding:10px}h1{font-size:24px}}
</style></head><body><p class="muted">DANCEMOTION / STEP 60 / NO MODEL RUNNING</p>
<h1>Same target · blocked here, supported elsewhere</h1>
<p>Three newly rendered times along a declared camera path. The bodies, complete poses and fixed-camera images remain unchanged. Green material points are exposed; magenta points are obstructed by another dancer; orange points are blocked within the same body; yellow marks unresolved boundaries. These are sampled surfaces, not a pixel mask or anatomical visibility.</p>
<div class="bar" id="cameras"></div>
<div class="bar"><button id="all">All views</button><button id="mobile">New view only</button><button id="none">No views</button><button id="reverse">Reverse display order</button><label>Display <select id="mode"><option value="witness">Four locked witnesses</option><option value="raw">Original RGB</option><option value="surface">All sampled surfaces</option><option value="oracle">Complete pose target (privileged)</option></select></label></div>
<div class="bar"><button id="before">Before overlap</button><button id="during">During overlap</button><button id="after">After overlap</button></div>
<p id="status" role="status">Loading a complete selected timestamp…</p><p id="error" role="alert"></p>
<main id="views" class="grid"></main>
<h2>Same four material targets · supervisor evidence</h2><p id="union"></p>
<div class="table"><table><thead><tr><th>Target part / sample</th><th>New camera evidence</th><th>Fixed donor</th><th>Selected supporting cameras</th></tr></thead><tbody id="witnesses"></tbody></table></div>
<p>Adding a donor does not relabel the blocked camera as seeing the target. No selected view means no exposure evidence; the complete world target remains available to the supervisor. Full skeleton overlays are truth, not inferred poses or detections.</p>
<details open><summary>Inspect a material point</summary><pre id="detail">Click a colored point. Its complete target is simulator truth, not predicted from RGB.</pre></details>
<details><summary>Image-only routing metadata, binary pixels omitted</summary><pre id="metadata"></pre></details>
<p class="muted">15 images: 3 new views + 12 reused fixed views. Three sparse instants are not smooth video. Camera selection is truth-informed curriculum design, not held-out generalization evidence. No new physics, body movement, relighting, learned tracking or fusion. This page contains privileged supervision and is not model input.</p>
<script id="DATA" type="application/json">'''+raw+'''</script><script src="review.js"></script></body></html>''').encode()
