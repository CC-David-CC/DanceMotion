"""Human-only complete-target/obstruction diagnostic; references original RGB."""
from __future__ import annotations
import json,os
from dm59_common import *
from dm59_measure import STATES


def render_page(root,data,catalog,plan,modules):
    sample_ids=list(plan['samples']);samples=[{'id':sid,**plan['samples'][sid]} for sid in sample_ids]
    frames=[];store=modules['dm55_io'].Store(root,catalog.assets)
    for f in FRAMES:
        frame=data['frames'][f];evidence=read(root,f'{WORK}/evidence_{f:06d}.json');views=[]
        for vid in data['byframe'][f]:
            v=data['views'][vid];row=catalog.by_id[v['observation_id']];record=evidence['views'][vid]
            ray_rows=[]
            for q in record['joint_queries']:
                s=q['surface'];hit=s['hit']
                ray_rows.append({'person_id':q['person_id'],'joint':q['joint'],'classification':s['classification'],
                    'pixel_xy':q['original_projection']['pixel_xy'],'joint_world_m':q['joint_world_m'],
                    'first_object':None if hit is None else hit['object_name'],
                    'first_owner':None if hit is None else hit['owner_id'],
                    'first_primitive':None if hit is None else hit['primitive'],
                    'distance_before_joint_m':None if hit is None else hit['distance_before_joint_m']})
            surface=[]
            for sid in sample_ids:
                r=record['surface_samples'][sid];p=r['projection'];hit=r['hit']
                surface.append([STATES.index(r['state']),None if p is None else p['pixel_xy'],
                    None if hit is None else hit['object_name'],None if hit is None else hit['distance_before_target_m'],
                    r.get('endpoint_competitor')])
            path=catalog.assets[row['image_asset_id']]['path']
            views.append({'observation_id':v['observation_id'],'stream_id':v['stream_id'],'camera_id':v['camera_id'],
               'width':row['width'],'height':row['height'],'image':os.path.relpath(path,VIEW).replace(os.sep,'/'),
               'people':v['image']['people'],'joint_evidence':ray_rows,'surface_samples':surface,
               'calibration':v['camera'],'complete_pose_target_ref':frame['world']['joint_truth_ref']})
        frames.append({'frame':f,'time_seconds':frame['truth']['time_seconds'],'world_sample_id':frame['world_id'],
                       'views':views})
    payload={'role':'SUPERVISOR_DIAGNOSTIC_NOT_MODEL_INPUT','fps':25,'frames':frames,'samples':samples,
             'states':list(STATES),'edges':data['edges'],'camera_order':[x['camera_id'] for x in frames[0]['views']]}
    raw=json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    return ('''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · Complete truth and view evidence</title><style>
*{box-sizing:border-box}body{max-width:1700px;margin:auto;padding:22px;background:#101b24;color:#edf5fb;font:15px system-ui,sans-serif}h1{font-size:29px}p{max-width:1200px;line-height:1.5;overflow-wrap:anywhere}.muted{color:#b5c7d4}.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;background:#223440;padding:12px;margin:12px 0}.bar label{display:flex;gap:6px;align-items:center}button,select{font:inherit;padding:8px;border-radius:5px;max-width:100%}input[type=range]{flex:1;min-width:150px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:12px}article{background:#203340;border:1px solid #496373;padding:8px;border-radius:7px}header{display:flex;justify-content:space-between;gap:8px;margin:0 0 6px}.picture{position:relative;aspect-ratio:16/9;background:#0a121a}.picture img,.picture svg{position:absolute;inset:0;width:100%;height:100%}.picture svg{pointer-events:none}.picture circle{pointer-events:all;cursor:pointer}a{color:#a8ddff}#status{padding:14px;border-left:4px solid #72c6e8;background:#1d3243}#error{color:#ffb9ab}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:320px;overflow:auto;background:#0a141d;padding:12px}.table{overflow:auto;max-height:450px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-bottom:1px solid #496373}th{position:sticky;top:0;background:#203340}.zero{border:2px dashed #d2a865;padding:22px}.legend{font-size:13px}#coverage{border-top:1px solid #496373;margin-top:22px}small{overflow-wrap:anywhere}@media(max-width:600px){body{padding:10px}h1{font-size:24px}}
</style></head><body><p class="muted">DANCEMOTION / STEP 59 / NO MODEL RUNNING</p>
<h1>Complete truth · limited camera evidence</h1>
<p>Original RGB stays unchanged. Every camera is paired with the same complete simulator pose, including hidden joints. Exposure labels measure fixed material samples on the actual meshes—not anatomical visibility or successful detection. No hallucinated pixels or predicted poses are present.</p>
<div class="bar" id="cameras"></div>
<div class="bar"><button id="all">All views</button><button id="mobile">Moving view only</button><button id="none">No views</button><button id="reverse">Reverse display order</button><label>Display <select id="mode"><option value="raw">Original RGB</option><option value="joint">Joint first-surface evidence</option><option value="surface">Sampled surface exposure</option><option value="oracle">Complete pose target (privileged)</option></select></label></div>
<div class="bar"><button id="play">Play</button><button id="previous">Previous</button><button id="next">Next</button><input id="scrub" type="range" min="0" max="24" value="0" step="1" aria-label="Shared source sample"><label>Speed <select id="speed"><option value="0.25">¼×</option><option value="0.5" selected>½×</option><option value="1">1×</option></select></label></div>
<p id="status" role="status">Loading one complete synchronized sample…</p><p id="error" role="alert"></p>
<p class="legend">Surface points: green = exposed sample; orange = blocked within the same part/body; magenta = another dancer; red = environment; gray = outside camera domain; yellow = unresolved boundary. Joint-center colors only identify the first owner. Cyan/dashed complete skeletons are privileged truth, not detections.</p>
<main id="views" class="grid"></main>
<section id="coverage"><h2>Selected-view geometric coverage · supervisor only</h2><p id="union"></p>
<p>The union counts the same material points across selected views. Zero exposed samples does <strong>not</strong> prove an entire limb is invisible. Exposing a surface does <strong>not</strong> uniquely determine its internal joint or metric pose. Targets remain complete even where this sampled evidence is absent.</p>
<div class="table"><table><thead><tr><th>Person / rendered part</th><th>Material samples</th><th>Exposed in ≥1 selected view</th><th>No selected exposure</th><th>Contributing cameras</th></tr></thead><tbody id="parts"></tbody></table></div></section>
<details open><summary>Inspect a geometric point</summary><pre id="detail">Click a surface sample or joint marker. The complete target is known from simulation; it has not been inferred from RGB.</pre></details>
<details><summary>Image-only metadata (binary payload omitted)</summary><pre id="metadata"></pre></details>
<p class="muted">25 saved instants, 125 original images, one-second presentation. No interpolation, RGB rendering, physics, model training or learned fusion. This page contains supervisor truth and can preload display assets; it must never be used as model input. Use the unchanged Python image/temporal readers.</p>
<script id="DATA" type="application/json">'''+raw+'''</script><script src="review.js"></script></body></html>''').encode()
