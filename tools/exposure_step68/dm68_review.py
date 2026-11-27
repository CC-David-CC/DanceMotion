"""Show existing native PNGs and exact audited current-view exposure counts."""
from __future__ import annotations
import json
from pathlib import PurePosixPath

from dm68_common import require


STATE_LABELS = {
    'exposed_sample': 'Exposed point', 'occluded_same_part': 'Same part first',
    'occluded_same_dancer': 'Same dancer first', 'occluded_other_dancer': 'Other dancer first',
    'occluded_environment': 'Environment first', 'outside_camera_domain': 'Outside domain',
    'boundary_unresolved': 'Unresolved',
}


def review_html(results):
    require(len(results) == 2 and [r['case']['name'] for r in results] == ['synchronous', 'cross_phase'],
            'Review must preserve both separate source performances')
    output = []
    for result in results:
        case, proof = result['case'], result['proof']
        require(proof['schema'] == 'dancemotion.step68.surface_catalog_proof.v1'
                and proof['status'] == 'RECORDED_MOTION_SURFACE_CATALOG_VERIFIED'
                and proof['subset_count'] == 192 and proof['observation_count'] == 30,
                'Missing complete current-view exposure proof')
        require([row['source_frame'] for row in proof['frames']] == case['source_frames']
                and proof['lineage_tokens'] == case['lineage_tokens'], 'Review source identity changed')
        for row in proof['frames']:
            require(len(row['views']) == 5 and len(row['subsets']) == 32
                    and {v['camera_id'] for v in row['views']} == set(case['camera_order']), 'Incomplete view/subset grid')
            for view in row['views']:
                path = view['png_path']
                require(isinstance(path, str) and '\\' not in path and '?' not in path and '#' not in path
                        and not PurePosixPath(path).is_absolute() and path.startswith('renders/')
                        and path.endswith('.png') and all(p not in ('', '.', '..') for p in path.split('/')),
                        'Invalid original PNG path')
                require(set(view['surface_state_counts']) == set(STATE_LABELS)
                        and sum(view['surface_state_counts'].values()) == 414, 'Missing material-point outcomes')
        output.append({'name': case['name'], 'cameras': case['camera_order'],
                       'frames': proof['frames'], 'lineage_tokens': proof['lineage_tokens']})
    data = json.dumps({'cases': output, 'states': STATE_LABELS}, ensure_ascii=True, allow_nan=False,
                      separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return ('''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>DanceMotion · Step68 exposure</title>
<style>
:root{color-scheme:dark;font:16px/1.5 system-ui,sans-serif;background:#111b23;color:#e7eff5}*{box-sizing:border-box}body{max-width:1500px;margin:auto;padding:24px}h1{font-size:1.8rem;margin-bottom:.35rem}h2{font-size:1.2rem}p{max-width:1100px}a{color:#8bdcd6}button,select{font:inherit;background:#203441;color:inherit;border:1px solid #78909e;border-radius:5px;padding:7px 10px}button{cursor:pointer}.panel{background:#1b2b36;border:1px solid #3e5667;border-radius:9px;padding:16px;margin:18px 0}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center}.cameras{display:flex;flex-wrap:wrap;gap:16px;margin:14px 0}.summary{color:#8bdcd6;font-size:1.1rem}.note,.status{color:#bbccd8;font-size:.92rem}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}figure{margin:0;border:1px solid #3e5667;border-radius:7px;overflow:hidden}img{display:block;width:100%;height:auto}figcaption{padding:8px 12px}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.86rem}th,td{border:1px solid #3e5667;padding:8px;text-align:left}td{font-variant-numeric:tabular-nums}code{overflow-wrap:anywhere}.error{color:#ffb9b0}input{accent-color:#8bdcd6}@media(max-width:760px){body{padding:14px}.grid{grid-template-columns:1fr}.controls{align-items:stretch;flex-direction:column}}
</style></head><body><h1>DanceMotion / Step68</h1>
<p>Surface exposure for two qualified motion recordings, using the original Step67 images.</p>
<p class="note">Each scene has its own 414 persistent primitive material points. A point on the far side of a visible body part may be obstructed. These counts are not visible skin area, a visible-body percentage, or anatomical-joint visibility.</p>
<p><a href="../../data/exposure_step68/report.json">Verification report</a> · <a href="../motion_step67/index.html">Original Step67 atlas and joint-overlay links</a></p>
<section class="panel"><div class="controls"><label>Motion <select id="case"></select></label><label>Original sample <select id="frame"></select></label><button id="all">All five views</button><button id="fixed">Four fixed views</button><button id="empty">Empty selection</button></div><div class="cameras" id="cameras"></div><p class="status" id="status" aria-live="polite"></p></section>
<section class="panel"><h2 id="heading"></h2><p class="summary" id="summary"></p><p id="target"></p><p class="note" id="contributors"></p><div class="table"><table><thead id="headers"></thead><tbody id="counts"></tbody></table></div></section>
<div class="grid" id="images"></div><section class="panel"><h2>Interpretation</h2>
<p>The selected cameras contribute only their current exposure evidence. Empty selection retains the complete simulator target and contributes no current exposed points. The two motion scenes are separate observation groups even when their timestamps match.</p>
<p class="note">The native pass copies evaluated geometry from the existing scenes. Its stored rays are recomputed in a separate ordinary-Python process using the same established intersection algorithm. This is geometric supervision; learned detection, identity association, fusion and generalization remain unmeasured.</p>
<p class="note">All source derivatives retain their Step66 and Step50 ancestry. Split assignment is unassigned, and training approval remains false.</p></section>
<noscript>This review needs JavaScript for sample and camera selection. The original atlas and JSON reports remain available through the links above.</noscript>
<script id="data" type="application/json">''' + data + '''</script><script>
"use strict";
const DATA=JSON.parse(document.getElementById("data").textContent),$=id=>document.getElementById(id);
const element=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};
let committed=null,requestToken=0;
for(const [i,c] of DATA.cases.entries()){const o=element("option",c.name);o.value=String(i);$("case").append(o);}
function controls(state){const c=DATA.cases[state.c];$("case").value=String(state.c);$("frame").replaceChildren();for(const [i,f] of c.frames.entries()){const o=element("option","Frame "+f.source_frame);o.value=String(i);$("frame").append(o);}$("frame").value=String(state.f);$("cameras").replaceChildren();for(const camera of c.cameras){const label=element("label"),box=document.createElement("input");box.type="checkbox";box.dataset.camera=camera;box.checked=state.names.includes(camera);box.addEventListener("change",()=>request({...state,names:Array.from($("cameras").querySelectorAll("input:checked")).map(x=>x.dataset.camera)}));label.append(box,document.createTextNode(" "+camera));$("cameras").append(label);}}
function same(a,b){return a.length===b.length&&a.every((x,i)=>x===b[i]);}
function load(view){return new Promise((resolve,reject)=>{const image=new Image();image.alt="Original native RGB: "+view.camera_id;image.onload=()=>Promise.resolve(typeof image.decode==="function"?image.decode():undefined).then(()=>resolve(image),reject);image.onerror=()=>reject(new Error("Could not load "+view.png_path));image.src="../../"+view.png_path;});}
async function request(state){const token=++requestToken,c=DATA.cases[state.c],frame=c.frames[state.f];state.names=c.cameras.filter(x=>state.names.includes(x));controls(state);$("status").textContent="Loading original images…";try{const views=state.names.map(name=>frame.views.find(v=>v.camera_id===name));const images=await Promise.all(views.map(load));if(token!==requestToken)return;const subset=frame.subsets.find(s=>same(s.selected_camera_ids,state.names));if(!subset)throw new Error("Missing audited camera selection");committed=state;$("heading").textContent=c.name+" · frame "+frame.source_frame+" · t = "+frame.timestamp_s.toPrecision(17)+" s";$("summary").textContent=subset.exposed_sample_count+" of "+subset.material_sample_count+" material points exposed in at least one selected view";$("target").textContent=state.names.length+" current images · 1 complete actor · 32 joint targets · "+subset.unsupported_sample_count+" points without current exposure support · "+subset.boundary_unresolved_sample_count+" unresolved unsupported points";const contributors=frame.views.filter(v=>subset.contributing_observation_ids.includes(v.observation_id)).map(v=>v.camera_id);$("contributors").textContent="Contributing current views: "+(contributors.join(", ")||"none");const head=element("tr");for(const label of ["Camera","Selected",...Object.values(DATA.states)])head.append(element("th",label));$("headers").replaceChildren(head);$("counts").replaceChildren();for(const camera of c.cameras){const view=frame.views.find(v=>v.camera_id===camera),row=element("tr");for(const value of [camera,state.names.includes(camera)?"yes":"no",...Object.keys(DATA.states).map(k=>view.surface_state_counts[k])])row.append(element("td",String(value)));$("counts").append(row);}$("images").replaceChildren();images.forEach((image,i)=>{const figure=element("figure"),a=element("a");a.href="../../"+views[i].png_path;a.append(image);figure.append(a,element("figcaption",views[i].camera_id+" / original PNG"));$("images").append(figure);});if(!images.length)$("images").append(element("p","No current image is selected. The complete target remains available to supervision."));$("status").textContent="Original images and their audited counts are displayed together.";}catch(error){if(token!==requestToken)return;if(committed)controls(committed);$("status").textContent=error.message+". The previous complete sample remains displayed.";}}
$("case").addEventListener("change",()=>{const c=Number($("case").value);request({c,f:0,names:DATA.cases[c].cameras.slice()});});
$("frame").addEventListener("change",()=>request({c:Number($("case").value),f:Number($("frame").value),names:Array.from($("cameras").querySelectorAll("input:checked")).map(x=>x.dataset.camera)}));
for(const [id,filter] of [["all",()=>true],["fixed",x=>x.startsWith("room_")],["empty",()=>false]])$(id).addEventListener("click",()=>{const c=Number($("case").value);request({c,f:Number($("frame").value),names:DATA.cases[c].cameras.filter(filter)});});
request({c:0,f:0,names:DATA.cases[0].cameras.slice()});
</script></body></html>''').encode('utf-8')
