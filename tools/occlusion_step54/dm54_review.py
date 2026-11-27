"""A view of original images plus sidecar evidence. No image editing or projection."""
from __future__ import annotations
import html
import json
import posixpath
from dm54_common import VIEW


def make_preview(manifests, observations, report):
    base=manifests['single_small']
    data={'cameras':base['camera_order'],'frames':base['selected_source_frames'],
          'people':observations['person_ids'],'skeleton_edges':base['skeleton_edges'],
          'counts':report['classification_counts'],'queries':observations['queries'],
          'images':{profile:[{'source_frame':i['source_frame'],'camera_id':i['camera_id'],
                              'src':posixpath.relpath(i['path'],VIEW),'sha256':i['file']['sha256']}
                             for i in m['images']] for profile,m in manifests.items()}}
    raw=json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<','\\u003c').replace('&','\\u0026')
    return ('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · first-surface evidence</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#111b23;color:#edf2f6;font:15px system-ui}
header{padding:18px 24px;border-bottom:1px solid #405461}h1{font-size:24px;margin:0 0 8px}p{line-height:1.5;max-width:1150px}
nav{display:flex;gap:14px;flex-wrap:wrap;align-items:center;padding:14px 24px;position:sticky;top:0;background:#1c2a34;z-index:5}
label{display:flex;gap:8px;align-items:center}select,button{padding:7px;border:1px solid #6b818f;background:#17242e;color:inherit;border-radius:4px}
main{padding:16px 24px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}article{background:#1e2d38;padding:12px;border-radius:8px}
h2{font-size:17px;margin:0 0 10px}.view{position:relative}.view img{width:100%;display:block}.view svg{position:absolute;inset:0;width:100%;height:100%}
svg line{stroke:#b6d8de;stroke-width:1;opacity:.6;pointer-events:none}svg text{font-size:13px;fill:white;stroke:#111;stroke-width:.4;pointer-events:none}
svg circle{stroke:#080e14;stroke-width:.8;cursor:pointer}.same_dancer{fill:#4cd9e8}.other_dancer{fill:#ffb44b}.environment{fill:#da89ff}.no_intersection{fill:#e2e6ec}.outside_camera_domain{fill:#ff6f8a}
.legend{padding:0 24px;display:flex;gap:18px;flex-wrap:wrap}.legend span:before{content:'●';margin-right:6px}.legend .same_dancer{color:#4cd9e8}.legend .other_dancer{color:#ffb44b}.legend .environment{color:#da89ff}.legend .no_intersection{color:#e2e6ec}
a{color:#9edcff}aside{padding:0 24px 30px}pre{white-space:pre-wrap;background:#182731;padding:16px;border:1px solid #405461;max-height:430px;overflow:auto}
#selection{font-weight:600}#totals{color:#d6e6ed}.empty{color:#ffca80}@media(max-width:850px){main{grid-template-columns:1fr}nav{position:static}}</style>
<header><h1>First surface before each recorded joint</h1><p>These are the original accepted images. Colored dots describe geometric ray intersections—not visible anatomy, image detections, or segmentation. <strong>Same dancer does not mean the joint is visible.</strong> Click or focus a dot for its owner, object, depth and triangle evidence.</p></header>
<nav><label>Recorded frame <select id="frame"></select></label><label>Lighting <select id="lighting"></select></label>
<label>Dancer <select id="person"></select></label><label>Show points <select id="category"></select></label>
<label><input type="checkbox" id="overlay" checked> Overlay</label><label><input type="checkbox" id="bones" checked> Skeleton lines</label></nav>
<p class="legend"><span class="same_dancer">Same dancer's surface</span><span class="other_dancer">Another dancer's surface</span><span class="environment">Room surface</span><span class="no_intersection">No intersection</span></p>
<p id="totals" style="padding:0 24px"></p><main id="views"></main>
<aside><p id="selection">Select a projected joint to inspect its first surface.</p><pre id="details">No point selected.</pre>
<p>Segment starts at the camera near clipping plane and ends before the joint center. Lighting changes do not change these geometric measurements. Missing categories are reported as zero, not manufactured. Three still timestamps only; no new render or simulation.</p></aside>
<script id="evidence" type="application/json">'''+raw+'''</script><script src="review.js"></script></html>''').encode()
