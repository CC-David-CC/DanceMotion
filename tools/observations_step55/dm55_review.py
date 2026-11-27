"""Privileged inspection page. This display data is never a learning input."""
from __future__ import annotations
import json
from pathlib import PurePosixPath
import posixpath
from dm55_io import *
from dm55_adapter import VIEW


def review_data(c, store, examples):
    t=c.supervision;rows={}
    for oid,row in sorted(c.by_id.items()):
        b=t['bindings'][oid];a=c.assets[row['image_asset_id']]
        rows[oid]={**row,'view_id':b['view_id'],'session_id':b['appearance_session_id'],
                   'image_url':posixpath.relpath(a['path'],VIEW)}
    views={}
    for vid,v in sorted(t['views'].items()):
        w=t['world_samples'][v['world_sample_id']]
        projections=store.resolve(v['projected_labels_ref'])
        allq=store.resolve(v['surface_queries_ref'])
        qmap={(allq[i]['person_id'],allq[i]['joint']):allq[i]['surface']['classification'] for i in v['surface_query_indices']}
        people=[{'id':p['id'],'joints':{j:{'xy':x['pixel_xy'],'classification':qmap[(p['id'],j)]} for j,x in p['joints'].items()}} for p in projections]
        # Skeleton edges are diagnostic only and sourced from the same annotation file.
        ref={**v['projected_labels_ref'],'pointer':'/skeleton_edges'}
        views[vid]={'camera_label':v['source_camera_id'],'world_sample_id':v['world_sample_id'],
                    'source_frame':w['source_frame'],'timestamp_s':w['timestamp_s'],'people':people,
                    'skeleton_edges':store.resolve(ref),
                    'counts':dict(__import__('collections').Counter(qmap.values()))}
    return {'observations':rows,'views':views,
            'sessions':{k:{'label':v['appearance_label']} for k,v in t['sessions'].items()},
            'world_samples':{k:{'source_frame':v['source_frame'],'timestamp_s':v['timestamp_s']} for k,v in t['world_samples'].items()},
            'groups':examples['groups'],'input_profile':c.observations['input_profile']}


def render_page(c,store,examples)->bytes:
    data=json.dumps(review_data(c,store,examples),sort_keys=True,separators=(',', ':'),allow_nan=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · observation index</title>
<style>
:root{color-scheme:dark;font:16px/1.5 system-ui,sans-serif;background:#101920;color:#e6edf1}body{margin:0;padding:24px;max-width:1700px;margin:auto}h1{font-size:1.6rem;margin:0 0 8px}p{max-width:1000px}a{color:#8cd8ed}section,.panel{background:#1d2c37;border:1px solid #314653;border-radius:10px;padding:16px;margin:16px 0}.toolbar{display:flex;gap:16px;flex-wrap:wrap;align-items:center}button,select{font:inherit;border:1px solid #658494;border-radius:5px;padding:6px 10px;background:#12232e;color:inherit}label{display:inline-flex;gap:6px;align-items:center;margin:4px 12px 4px 0}#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:18px}.card{background:#1d2c37;border-radius:8px;overflow:hidden;padding:12px}h3{font-size:1rem;margin:0 0 8px}.picture{position:relative}.picture img{display:block;width:100%;height:auto}.picture svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.muted{color:#a3b9c7}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#101920;padding:12px;border-radius:6px}#status{font-weight:600}#error{color:#ffb3a8}input{accent-color:#72d4e6}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #e4bc52;outline-offset:2px}svg text{paint-order:stroke;stroke:#12202c;stroke-width:2px;fill:#fff;font-size:12px}#truth{border-left:4px solid #e4bc52;padding-left:12px}.badge{font-size:.8rem;border:1px solid #4b6577;padding:3px 6px;border-radius:4px}.empty{padding:40px;background:#1d2c37;border:1px dashed #658494}
*{box-sizing:border-box}.toolbar label{flex-wrap:wrap;max-width:100%;min-width:0}select{max-width:100%}section,.card,#truth{min-width:0;overflow-wrap:anywhere}
</style>
<h1>DanceMotion · camera-independent observation index</h1>
<p class="muted">36 existing images, three sparse timestamps. Select any camera subset without changing the authoritative scene. This is a data-interface demonstration, not a fusion model or video.</p>
<section><div class="toolbar"><label>Appearance session <select id="session"></select></label><label>Retained source sample <select id="sample"></select></label></div><div id="cameras"></div>
<div class="toolbar"><button id="one">One view</button><button id="all">All views</button><button id="none">No current views</button><button id="reverse">Reverse display order</button></div>
<label><input type="checkbox" id="overlay">Show privileged supervision overlays (not model inputs)</label>
<p id="status" aria-live="polite"></p><p id="error" aria-live="assertive"></p><div id="truth" hidden></div></section>
<div id="cards"></div>
<section><h2>Image-only interface preview</h2><p class="muted">Only image bytes, original synchronized timestamps, dimensions, and opaque routing tokens cross this interface. The JSON below omits the binary image payload. Routing tokens are bookkeeping, not features for a model to embed.</p><pre id="inputs"></pre></section>
<section><h2>What this does not establish</h2><p>No camera pose estimation, moving-camera run, asynchronous synchronization, multi-room association, training, or learned fusion occurs. The sampler knows which exposures belong together. All three appearance sessions share source lineage and remain unassigned to dataset splits.</p><p>The diagnostic page may show source camera names, world-sample handles, actor IDs, and geometric obstruction. None is added to the image-only SensorInput record. A same-dancer first hit is not anatomical visibility.</p></section>
<script id="review-data" type="application/json">'''+data+'''</script><script src="review.js"></script></html>'''
    return html.encode()
