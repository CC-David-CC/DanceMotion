"""Create a local diagnostic comparing actual captured observations, no synthetic imagery."""
import json,os
from dm57_common import *

def render(catalog,root,modules):
    store=modules['dm55_io'].Store(root,catalog.assets); rows=[]
    for oid,row in catalog.by_id.items():
        s=catalog.supervised(oid);v=s['view'];w=s['world_sample'];asset=catalog.assets[row['image_asset_id']]
        rows.append({'id':oid,'stream':row['stream_id'],'camera':v['source_camera_id'],'time':row['timestamp_s'],
                     'frame':w['source_frame'],'world':v['world_sample_id'], 'width':row['width'],'height':row['height'],
                     'path':os.path.relpath(asset['path'],VIEW),'people':store.resolve(v['projected_labels_ref']),
                     'calibration':store.resolve(v['camera_sample_ref'])})
    base=strict(safe(root,BASE).read_bytes())
    payload=json.dumps({'rows':rows,'frames':list(FRAMES),'edges':base['skeleton_edges']},separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    return ('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · moving recording camera</title><style>
*{box-sizing:border-box}body{margin:24px auto;padding:0 20px;max-width:1500px;background:#111b23;color:#edf2f6;font:16px system-ui;line-height:1.5}h1{font-size:28px}.controls{padding:14px;background:#20313e;display:flex;flex-wrap:wrap;gap:16px}button,select{font:inherit;padding:8px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:16px;margin-top:16px}article{min-width:0;padding:12px;background:#20313e;border:1px solid #476071;border-radius:8px}.image{position:relative;aspect-ratio:16/9}img,svg{position:absolute;inset:0;width:100%;height:100%}svg{pointer-events:none}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#091018;padding:12px}a{color:#a6e2ff}.tag{color:#ffd48a}#error{color:#ffc5c5}p,strong,label{overflow-wrap:anywhere}select{max-width:100%}</style>
<p>DANCEMOTION / STEP 57 / SUPERVISED DIAGNOSTIC — NO MODEL RUNNING</p><h1>One recorded world · five camera streams</h1>
<p>The four fixed-camera images are reused unchanged. Only <strong>camera_mobile_001</strong> is newly rendered at its declared pose. Three sparse timestamps are not a video. Camera calibration and overlays below are privileged supervision, never image-only model inputs.</p>
<div class="controls"><label>Recorded frame <select id="frame"></select></label><label><input id="overlay" type="checkbox"> Privileged skeleton overlay</label><label><input id="moving" type="checkbox"> Moving view only</label><button id="reverse">Reverse display order</button></div><p id="status"></p><p id="error"></p><main id="views"></main><h2>Moving camera calibration · supervisor only</h2><pre id="calibration"></pre><p>First-surface supervision: not measured for these views. No estimated camera pose, learned association, or learned fusion. The original .blend is not saved or rebuilt.</p>
<script id="DATA" type="application/json">'''+payload+'''</script><script src="review.js"></script></html>''').encode()
