"""Privileged operator page, not a model input serialization."""
from __future__ import annotations
import json
import os
from dm55_io import require
from dm56_shared import VIEW


def render_page(c, store, schedules, trace) -> bytes:
    images = {}; stream_names = {}; targets = {}
    for oid,row in c.by_id.items():
        t = c.supervised(oid); v=t['view']; w=t['world_sample']
        asset = c.assets[row['image_asset_id']]
        images[oid] = {'path':os.path.relpath(asset['path'],VIEW).replace(os.sep,'/'),
                      'people':store.resolve(v['projected_labels_ref']), 'source_frame':w['source_frame']}
        stream_names[row['stream_id']] = v['source_camera_id']
        targets[str(row['timestamp_s'])] = v['world_sample_id']
    ep = next(iter(c.supervision['episodes'].values()))
    ann_ref = next(iter(c.supervision['sessions'].values()))['source_annotations']
    annotations = store.resolve(ann_ref)
    data = {'schema':'dancemotion.temporal_review.v1', 'role':'PRIVILEGED_DIAGNOSTIC_NOT_MODEL_INPUT',
            'observations':c.by_id, 'images':images, 'stream_names':stream_names,
            'world_targets_by_timestamp':targets, 'schedules':schedules,
            'reference_trace':trace, 'edges':annotations['skeleton_edges'],
            'presentation_fps':annotations['capture_schedule']['presentation_fps'],
            'lineage':ep['leakage_group_id']}
    payload = json.dumps(data,separators=(',',':'),sort_keys=True,allow_nan=False).replace('<','\\u003c')
    html = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · Temporal observations</title>
<style>
*{box-sizing:border-box}:root{color-scheme:dark;font:15px system-ui,sans-serif;background:#10141b;color:#edf2f7}body{margin:0 auto;max-width:1500px;padding:24px}h1{font-size:28px;margin:.2em 0}h2{font-size:19px}p{max-width:1000px;line-height:1.5}.muted{color:#acb9c9}.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:12px;background:#1d2530;border-radius:10px;margin:14px 0}button,select,input{font:inherit}button,select{background:#293749;color:#fff;border:1px solid #61758d;padding:8px;border-radius:6px}button:disabled{opacity:.45}input[type=range]{flex:1;min-width:200px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:12px}.card{background:#1c232e;border:1px solid #3c495b;border-radius:8px;overflow:hidden}.title{padding:9px 12px;font-weight:600}.image{position:relative;aspect-ratio:16/9;background:#0d1016}.image img,.image svg{position:absolute;width:100%;height:100%;inset:0}.image svg{pointer-events:none}.banner{padding:14px;border-left:4px solid #77b6ff;background:#1c2c40}.gap{padding:28px;text-align:center;border:2px dashed #d2a865;color:#ffe0a6}.history{display:flex;flex-wrap:wrap;gap:10px}.history article{flex:1;min-width:220px;background:#1b222d;padding:12px;border:1px solid #54616e;border-radius:6px}.history img{display:block;width:160px;height:90px;margin-top:8px;opacity:.7}.history code{overflow-wrap:anywhere}.stale{color:#ffcd7a}.fresh{color:#9ee6c2}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:300px;overflow:auto;background:#0c1017;padding:12px}label{display:flex;flex-wrap:wrap;gap:8px;align-items:center;min-width:0;max-width:100%}select{min-width:0;max-width:100%}#scenario{width:480px}p,small{overflow-wrap:anywhere}#error{color:#ffc5c5}small{font-size:12px}.legend{font-size:13px}
</style></head><body>
<p class="muted">DANCEMOTION / STEP 56 / NO MODEL RUNNING</p><h1>Temporal observations</h1>
<p>Original two-dancer images, delivered on their exact recorded clock. A missing view is absent—not a repeated frame. History below is explicitly old evidence. This page is an operator diagnostic, not a model-input file.</p>
<div class="bar"><label>Delivery schedule <select id="scenario"></select></label><button id="reverse">Reverse display order</button><label><input id="overlay" type="checkbox">Privileged skeleton overlays</label></div>
<div class="bar"><button id="restart">Restart</button><button id="back">Previous</button><button id="play" disabled>Play</button><button id="next">Next</button><input id="scrub" aria-label="Recorded sample" type="range" min="0" max="24" value="0"><label>Speed <select id="speed"><option value="0.25">¼×</option><option value="0.5" selected>½×</option><option value="1">1×</option></select></label></div>
<div id="status" class="banner" aria-live="polite"></div><p id="error" role="alert"></p>
<h2>Current observations</h2><div id="current" class="grid"></div>
<h2>Retained received history <small class="muted">Up to eight samples per seen stream</small></h2>
<p class="legend">These are NOT current camera inputs. A returning stream keeps its routing identity; missing samples are never backfilled. Scrubbing reconstructs the selected causal prefix from its beginning.</p>
<label><input id="thumbnails" type="checkbox">Show last received images in the history section, marked with their age</label><div id="history" class="history"></div>
<h2>Image-only delivery metadata</h2><p class="muted">Binary PNG payloads are omitted here. Routing tokens are bookkeeping, not model features.</p><pre id="metadata"></pre>
<section id="privileged" hidden><h2>Supervisor only</h2><p id="target"></p><p>First-surface supervision: <strong>not measured</strong> for this two-person sequence. Hidden joints remain geometric labels, not detections. An offline target during a gap does not become a current observation.</p></section>
<p class="muted">25 samples, nominal 7.00–7.96 s; 1 second of presentation at 25 fps. No new RGB, interpolation, physics, camera movement, network simulation, or learned fusion. Display assets can be preloaded; the Python temporal reader only emits actually delivered causal histories.</p>
<script id="DATA" type="application/json">__DATA__</script><script src="review.js"></script></body></html>'''
    return html.replace('__DATA__',payload).encode()
