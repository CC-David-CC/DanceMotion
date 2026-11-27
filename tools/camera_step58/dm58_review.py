"""Presentation of shared-reader output. No projection, pose, or delivery inference."""
from __future__ import annotations
import json, os
from dm58_common import VIEW, CAMERA


def render_page(catalog, root, modules, trace):
    store=modules['dm55_io'].Store(root,catalog.assets)
    images={};names={};worlds={};calibrations={};phases={}
    for oid,row in catalog.by_id.items():
        sup=catalog.supervised(oid);v=sup['view'];w=sup['world_sample'];asset=catalog.assets[row['image_asset_id']]
        images[oid]={'path':os.path.relpath(asset['path'],VIEW).replace(os.sep,'/'),
                     'people':store.resolve(v['projected_labels_ref']),'source_frame':w['source_frame']}
        names[row['stream_id']]=v['source_camera_id'];worlds[str(row['timestamp_s'])]=v['world_sample_id']
        if v['source_camera_id']==CAMERA:
            calibrations[oid]=store.resolve(v['camera_sample_ref'])
            frame=w['source_frame'];phases[str(row['timestamp_s'])]='Initial hold' if frame<=717 else 'Final hold' if frame>=781 else 'Moving'
    session=next(iter(catalog.supervision['sessions'].values()))
    annotations=store.resolve(session['source_annotations'])
    data={'role':'PRIVILEGED_DIAGNOSTIC_NOT_MODEL_INPUT','observations':catalog.by_id,'images':images,
          'stream_names':names,'world_targets':worlds,'camera_samples':calibrations,'phases':phases,
          'trace':trace,'edges':annotations['skeleton_edges'],'fps':25,'default_scenario_id':'all_views'}
    payload=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    return ('''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · Five synchronized views</title><style>
*{box-sizing:border-box}body{margin:0 auto;padding:22px;max-width:1700px;font:15px system-ui,sans-serif;background:#101b24;color:#edf5fb}h1{font-size:29px;margin-bottom:8px}p{line-height:1.5;max-width:1100px;overflow-wrap:anywhere}small,summary{overflow-wrap:anywhere}button,select{font:inherit;padding:8px;border-radius:5px}button:disabled{opacity:.5}.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;background:#223440;padding:12px;margin:14px 0}.bar label{display:flex;gap:7px;align-items:center}input[type=range]{flex:1;min-width:180px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:12px}article{background:#203340;border:1px solid #496373;padding:8px;border-radius:7px}header{display:flex;justify-content:space-between;gap:8px;margin-bottom:6px}a{color:#a8ddff}.picture{position:relative;aspect-ratio:16/9}.picture img,.picture svg{position:absolute;inset:0;width:100%;height:100%}.picture svg{pointer-events:none}small,.muted{color:#b5c7d4}#status{padding:14px;border-left:4px solid #72c6e8;background:#1d3243;overflow-wrap:anywhere}#error{color:#ffb9ab}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:250px;overflow:auto;background:#0a141d;padding:12px}details{margin:16px 0}select{max-width:100%}@media(max-width:600px){body{padding:10px}h1{font-size:24px}}
</style></head><body><p class="muted">DANCEMOTION / STEP 58 / NO MODEL RUNNING</p><h1>Five views · one recorded clock</h1>
<p>The additional camera holds, moves, then holds again. All panels show the same original world sample. The 100 fixed-camera images and three accepted moving-camera images are unchanged; only 22 missing viewpoints are newly rendered.</p>
<div class="bar"><label>Views <select id="scenario"></select></label><button id="reverse" data-ready disabled>Reverse display order</button><label><input id="overlay" type="checkbox" data-ready disabled>Privileged skeleton overlays</label></div>
<div class="bar"><button id="play" data-ready disabled>Play</button><button id="previous" data-ready disabled>Previous</button><button id="next" data-ready disabled>Next</button><input id="scrub" type="range" min="0" max="24" value="0" step="1" aria-label="Shared sample" data-ready disabled><label>Speed <select id="speed" data-ready disabled><option value="0.25">¼×</option><option value="0.5" selected>½×</option><option value="1">1×</option></select></label><label><input id="loop" type="checkbox" data-ready disabled>Loop display</label></div>
<p id="status" role="status">Loading the first complete sample…</p><p id="error" role="alert"></p><main id="views" class="grid"></main>
<details><summary>Image-only reader metadata (PNG payloads omitted)</summary><pre id="metadata"></pre></details>
<section id="privileged" hidden><h2>Supervisor only</h2><p id="target"></p><pre id="camera"></pre><p>Skeletons are geometric ground truth, not detected or necessarily visible landmarks. First-surface labels are <strong>not measured</strong> for this sequence.</p></section>
<p class="muted">25 samples, nominal 7.00–7.96 s; 1 second of presentation at 25 fps. No interpolated images, changed body motion, camera estimation, or learned fusion. Looping jumps from the last recorded sample back to the first—it is not continuous physical motion. This diagnostic page includes privileged labels and may prefetch display assets; use the unchanged Python readers for causal model inputs.</p>
<script id="DATA" type="application/json">'''+payload+'''</script><script src="review.js"></script></body></html>''').encode()
