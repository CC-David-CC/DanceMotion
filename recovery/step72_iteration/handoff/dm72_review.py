"""Offline native-image review, using the verifier's measurements unchanged."""
from __future__ import annotations

import json
from pathlib import Path
import struct

from dm72_io import ordinary, publish, read, require, sha


MODELS = ('source', 'narrow', 'broad')
LABELS = {'source': 'Starting checkpoint', 'narrow': 'Practice: 20 images', 'broad': 'Practice: 320 images'}
COHORTS = ('reserved', 'narrow_fit', 'training', 'historical')
COHORT_LABELS = {'reserved': 'Reserved performances', 'narrow_fit': 'Fresh original four states',
                 'training': 'All broader practice images', 'historical': 'Historical original images'}


def points(value):
    require(isinstance(value, list) and len(value) == 32
            and all(isinstance(p, list) and len(p) == 2 for p in value), 'Incomplete review coordinates')


def write_review(root):
    root = Path(root).resolve()
    dataset = read(root, 'dataset.json')
    report = read(root, 'results/verification.json')
    require(report['status'] == 'STEP72_FINAL_COMPARISON_VERIFIED'
            and report['execution_complete'] is True
            and report['independent_generalization_test'] is False
            and report['source_family_count'] == 1, 'Completed bounded comparison required')
    rows = dataset['rows']
    ids = [r['sample_id'] for r in rows]
    require(len(ids) == len(set(ids)) == 500, 'Review record inventory changed')
    predictions, metrics, models = {}, {}, {}
    for name in MODELS:
        bound = report['prediction_files'][name]
        require(sha(ordinary(root, bound['path'])) == bound['sha256'], 'Prediction file changed')
        prediction = read(root, bound['path'])
        require(prediction['normalization_width_px'] == 1280 and prediction['model'] == name
                and [r['sample_id'] for r in prediction['rows']] == ids, 'Prediction identities differ')
        predictions[name] = prediction['rows']
        for row in prediction['rows']:
            points(row['pixel_xy'])
        cohorts = report['models'][name]['cohorts']
        metrics[name] = {}
        for cohort in ('training', 'reserved', 'historical'):
            measured = cohorts[cohort]
            for row in measured['per_image']:
                require(row['sample_id'] not in metrics[name], 'Duplicate primary-cohort image metric')
                metrics[name][row['sample_id']] = row
        require(set(metrics[name]) == set(ids), 'Missing authoritative per-image measurements')
        models[name] = {'label': LABELS[name], 'cohorts': {
            c: {'label': COHORT_LABELS[c], 'sample_count': cohorts[c]['sample_count'],
                'groups': cohorts[c]['groups']} for c in COHORTS}}
    samples = []
    for index, row in enumerate(rows):
        path = ordinary(root, row['image_path'])
        require(sha(path) == row['image_sha256'], 'Original PNG changed')
        with path.open('rb') as f:
            header = f.read(26)
        require(header[:8] == b'\x89PNG\r\n\x1a\n' and header[12:16] == b'IHDR'
                and struct.unpack('>II', header[16:24]) == (1280, 720), 'Native review PNG required')
        points(row['pixel_xy'])
        samples.append({'id': row['sample_id'], 'image': '../' + row['image_path'],
                        'case': row['case_id'], 'camera': row['camera_id'], 'frame': row['source_frame'],
                        'role': row['role'], 'narrow': row['narrow_fit'], 'truth': row['pixel_xy'],
                        'predictions': {n: predictions[n][index]['pixel_xy'] for n in MODELS},
                        'metrics': {n: metrics[n][row['sample_id']] for n in MODELS},
                        'identity': {k: row[k] for k in ('sample_id', 'world_state_id', 'source_time_s',
                                                       'image_path', 'image_sha256', 'nearest_training_pose_rms_m')}})
    payload = {'samples': samples, 'names': dataset['joint_names'], 'edges': dataset['skeleton_edges'],
               'models': models, 'model_order': list(MODELS), 'cohort_order': list(COHORTS),
               'comparison': report['comparisons']}
    data = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    output = root / 'results/index.html'
    publish(output, TEMPLATE.replace('__DATA__', data).encode())
    return output


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · Step72 coverage comparison</title><style>
:root{color-scheme:dark;--bg:#0c141c;--card:#17232e;--line:#354757;--muted:#bdcbd6;--target:#ffb0dc;--pred:#76e6ec;--accent:#ffd087}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf4f8;font:16px/1.5 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:clamp(28px,4vw,42px);line-height:1.15;margin:8px 0 16px}h2{font-size:24px;margin:0 0 14px}h3{font-size:18px;margin:0 0 8px}p{margin:8px 0 15px}.muted{color:var(--muted)}.eyebrow{color:var(--pred);font-size:13px;letter-spacing:.08em;text-transform:uppercase}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:22px 0}.card,section{background:var(--card);border:1px solid var(--line);border-radius:13px;padding:20px}.card strong{display:block;font-size:30px;margin-top:14px;font-variant-numeric:tabular-nums}.card small{display:block;color:var(--muted);margin-top:8px}section{margin-bottom:20px}.notice{border-left:3px solid var(--accent);padding-left:15px}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:14px}.control{display:flex;flex-direction:column;gap:4px;flex:1;min-width:160px}.control span{font-size:13px;color:var(--muted)}button,select{font:inherit;background:#0c1721;border:1px solid #657d8e;color:white;padding:9px 12px;border-radius:7px}select{width:100%}button{cursor:pointer}button:hover{background:#263a49}input{accent-color:var(--pred)}.target{color:var(--target)}.prediction{color:var(--pred)}canvas{display:block;width:100%;height:auto;background:#070d12;border:1px solid var(--line);border-radius:8px}.below{display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;margin:12px 0}.inspection{display:grid;grid-template-columns:minmax(280px,384px) 1fr;gap:22px;margin-top:22px}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 11px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600}.num{text-align:right;font-variant-numeric:tabular-nums}tr.active{background:#233d48}tr.groupstart td{border-top:2px solid #637888}code{font-size:13px;overflow-wrap:anywhere;white-space:pre-wrap}.error{color:#ffb0b0}a{color:var(--pred)}footer{color:var(--muted);font-size:14px;padding-bottom:24px}@media(max-width:900px){main{padding:15px}.card,section{padding:15px}.inspection{grid-template-columns:1fr}#magnifier{max-width:384px}}@media(max-width:650px){.cards{grid-template-columns:1fr}.control{min-width:45%}}
</style></head><body><main>
<div class="eyebrow">DanceMotion / Step72 / Paired coverage experiment</div>
<h1>Does broader practice help on reserved performances?</h1>
<p>Both learning runs started from the same saved model and Adam state. Each received 2,000 updates and 40,000 image exposures. One practiced four body states; the other practiced 64 sampled states. All fresh images use the same renderer, room, body, lights and five camera paths.</p>
<p class="notice">The reserved left and right performances share the training recordings’ source family. This measures transfer within that family. Every frozen reserved observation is scored, including near-rest poses. No checkpoint is automatically selected or promoted.</p>
<div class="cards" id="cards"></div><p id="comparisontext" class="muted"></p>
<section><h2>Inspect the original images and predictions</h2>
<div class="controls"><label class="control"><span>Records</span><select id="scope"></select></label><label class="control"><span>Checkpoint</span><select id="model"></select></label><label class="control"><span>Performance</span><select id="case"></select></label><label class="control"><span>Camera</span><select id="camera"></select></label><label class="control"><span>Source frame</span><select id="frame"></select></label></div>
<div class="controls"><button id="previous" type="button">Previous frame</button><button id="next" type="button">Next frame</button><label class="target"><input id="truth" type="checkbox" checked> Projected targets</label><label class="prediction"><input id="prediction" type="checkbox" checked> Selected prediction</label><label><input id="bones" type="checkbox" checked> Skeleton lines</label><label><input id="errors" type="checkbox"> Error segments</label></div>
<canvas id="image" width="1280" height="720" aria-label="Original RGB with optional native target and model prediction overlays"></canvas>
<div class="below"><span id="selection"></span><span class="muted">Original: 1280 × 720 · Model input: 640 × 360</span></div>
<p id="loaderror" class="error" role="status"></p><p class="muted">Hide the overlays to see the original PNG. Changing the record filter never changes a frame’s coordinate mapping. All 32 geometric joint centers are scored, including ambiguous or occluded centers.</p>
<div class="inspection"><div><h3>Native-pixel magnifier</h3><label class="control"><span>Center on a target joint</span><select id="joint"></select></label><canvas id="magnifier" width="384" height="384" aria-label="96 original pixels enlarged four times"></canvas><p class="muted">Move over the image or select a joint. A 96 × 96 native-pixel window is enlarged 4× with nearest-neighbor sampling. This crop is for review only.</p><p class="muted" id="cropcoords"></p></div><div><h3>Measured errors for this image</h3><div class="tablewrap"><table><thead><tr><th>Checkpoint</th><th class="num">Mean px</th><th class="num">Median px</th><th class="num">Worst px</th></tr></thead><tbody id="imagemetrics"></tbody></table></div><p class="muted">Values are copied from the separate checkpoint verifier. The historical rows retain the old PNG bytes; the fresh rows were rendered together for this comparison.</p><details><summary>Observation identity and pose-distance audit</summary><code id="identity"></code></details></div></div>
</section>
<section><h2>Same observations, three checkpoints</h2><div class="tablewrap"><table><thead><tr><th>Records</th><th>Checkpoint</th><th class="num">Images</th><th class="num">Mean px</th><th class="num">95th percentile px</th><th class="num">Worst px</th><th class="num">Joints &gt;8 px</th></tr></thead><tbody id="cohorts"></tbody></table></div><p class="muted">The historical Step69 and Step70 fit-goal failures remain unchanged. The old mean ≤2 px and worst ≤8 px targets are reported separately in the JSON; counts above 8 px on reserved images are descriptive.</p></section>
<section><h2>Fixed cameras, moving camera and hands</h2><div class="tablewrap"><table><thead><tr><th>Records</th><th>Checkpoint</th><th class="num">Fixed mean</th><th class="num">Fixed worst</th><th class="num">Moving mean</th><th class="num">Moving worst</th><th class="num">Hands mean</th><th class="num">Hands worst</th></tr></thead><tbody id="groups"></tbody></table></div><p class="muted">All values are native pixels. Denser timestamps provide more body poses and more positions along the moving camera’s unchanged path. Fixed views keep camera position constant. Hands means both wrists, palms and fingertips.</p></section>
<footer>480 fresh image records +20 historical records. Duplicate RGB and near-rest states are reported in <a href="dataset_audit.json">the dataset audit</a>. Full numerical evidence: <a href="verification.json">checkpoint verification</a>, <a href="run_report.json">run report</a>, and <a href="../dataset.json">observation manifest</a>. Source truth, RGB input and learned estimates remain distinct. These results do not establish visibility inference, tracking, fusion, crowd accuracy or real-camera transfer.</footer>
</main><script>
'use strict';const D=__DATA__;
const q=s=>document.querySelector(s),fmt=x=>x===null?'—':Number(x).toFixed(3),unique=a=>[...new Set(a)];
const scope=q('#scope'),model=q('#model'),cases=q('#case'),camera=q('#camera'),frame=q('#frame'),joint=q('#joint');
const image=q('#image'),mag=q('#magnifier'),ctx=image.getContext('2d'),mctx=mag.getContext('2d');
const indices=new Map(D.names.map((name,i)=>[name,i])),byId=new Map(D.samples.map(s=>[s.id,s]));
let current=null,loaded=null,ticket=0,center={x:640,y:360},frames=[];
function option(select,value,label){const o=document.createElement('option');o.value=String(value);o.textContent=label;select.append(o);}
function options(select,values,label){const old=select.value;select.replaceChildren();for(const v of values)option(select,v,label(v));select.value=values.map(String).includes(old)?old:String(values[0]);}
function text(parent,tag,value,cls){const n=document.createElement(tag);n.textContent=value;if(cls)n.className=cls;parent.append(n);return n;}
function row(parent,values,active=false,first=false){const r=document.createElement('tr');if(active)r.classList.add('active');if(first)r.classList.add('groupstart');values.forEach((v,i)=>text(r,'td',v,i>1?'num':''));parent.append(r);}
for(const [value,label] of [['reserved','Reserved performances ·160'],['narrow_fit','Fresh original four states ·20'],['training','All broader practice ·320'],['historical','Historical original images ·20'],['all','All records ·500']])option(scope,value,label);
scope.value='reserved';for(const n of D.model_order)option(model,n,D.models[n].label);model.value='broad';for(const n of D.names)option(joint,n,n);joint.value='left_palm';
for(const name of D.model_order){const item=D.models[name],m=item.cohorts.reserved.groups.all,c=document.createElement('div');c.className='card';text(c,'h3',item.label);text(c,'small','160 reserved image records');text(c,'strong',fmt(m.mean_error_px)+' px mean');text(c,'small',fmt(m.p95_error_px)+' px at 95th percentile · '+fmt(m.max_error_px)+' px worst');q('#cards').append(c);}
q('#comparisontext').textContent='Broader minus narrow practice on the primary reserved score: '+fmt(D.comparison.broad_minus_narrow_px)+' px. Negative means lower error with broader practice. This is one paired run on related performances.';
for(const cohort of D.cohort_order){D.model_order.forEach((name,i)=>{const c=D.models[name].cohorts[cohort],m=c.groups.all;row(q('#cohorts'),[c.label,D.models[name].label,c.sample_count,fmt(m.mean_error_px),fmt(m.p95_error_px),fmt(m.max_error_px),m.above_8px_count],false,i===0);});}
for(const cohort of ['reserved','narrow_fit']){D.model_order.forEach((name,i)=>{const c=D.models[name].cohorts[cohort],g=c.groups;row(q('#groups'),[c.label,D.models[name].label,fmt(g.fixed.mean_error_px),fmt(g.fixed.max_error_px),fmt(g.moving.mean_error_px),fmt(g.moving.max_error_px),fmt(g.hands.mean_error_px),fmt(g.hands.max_error_px)],false,i===0);});}
function eligible(){return D.samples.filter(s=>scope.value==='all'||(scope.value==='narrow_fit'?s.narrow:s.role===scope.value));}
function choose(){const pool=eligible();options(cases,unique(pool.map(s=>s.case)),v=>v);const c=pool.filter(s=>s.case===cases.value);options(camera,unique(c.map(s=>s.camera)),v=>v);frames=c.filter(s=>s.camera===camera.value).sort((a,b)=>a.frame-b.frame||a.role.localeCompare(b.role));options(frame,frames.map(s=>s.id),id=>{const s=byId.get(id);return 'Frame '+s.frame+' · '+s.role;});select();}
function resetCenter(){const p=current.truth[indices.get(joint.value)];center={x:p[0],y:p[1]};}
function metrics(){q('#imagemetrics').replaceChildren();for(const name of D.model_order){const m=current.metrics[name];row(q('#imagemetrics'),[D.models[name].label,fmt(m.mean_error_px),fmt(m.median_error_px),fmt(m.max_error_px)],name===model.value);}q('#selection').textContent=current.case+' · '+current.camera+' · frame '+current.frame+' · '+current.role;q('#identity').textContent=JSON.stringify(current.identity,null,2);}
function select(){current=byId.get(frame.value);metrics();resetCenter();loaded=null;const t=++ticket;paint();q('#loaderror').textContent='';const source=new Image();source.onload=()=>{if(t!==ticket)return;if(source.naturalWidth!==1280||source.naturalHeight!==720){q('#loaderror').textContent='Unexpected PNG dimensions; overlay stopped.';return;}loaded=source;paint();};source.onerror=()=>{if(t===ticket)q('#loaderror').textContent='Image unavailable. Extract the complete return ZIP and retain its directory structure.';};source.src=current.image;}
function skeleton(c,p,color){if(!q('#bones').checked)return;c.save();c.strokeStyle=color;c.globalAlpha=.72;c.lineWidth=1.3;c.beginPath();for(const [a,b]of D.edges){const x=p[indices.get(a)],y=p[indices.get(b)];c.moveTo(...x);c.lineTo(...y);}c.stroke();c.restore();}
function dots(c,p,color,outline){c.save();c.strokeStyle=color;c.fillStyle=color;c.lineWidth=1.25;for(const [x,y]of p){c.beginPath();c.arc(x,y,outline?2.2:1.7,0,Math.PI*2);if(outline)c.stroke();else c.fill();}c.restore();}
function overlays(c){const p=current.predictions[model.value];if(q('#errors').checked){c.save();c.strokeStyle='#ffd087';c.lineWidth=.85;c.beginPath();current.truth.forEach((v,i)=>{c.moveTo(...v);c.lineTo(...p[i]);});c.stroke();c.restore();}if(q('#truth').checked){skeleton(c,current.truth,'#ffb0dc');dots(c,current.truth,'#ffb0dc',true);}if(q('#prediction').checked){skeleton(c,p,'#76e6ec');dots(c,p,'#76e6ec',false);}}
function magnify(){mctx.setTransform(1,0,0,1,0,0);mctx.clearRect(0,0,384,384);if(!loaded)return;const x=Math.max(0,Math.min(1184,Math.floor(center.x)-48)),y=Math.max(0,Math.min(624,Math.floor(center.y)-48));mctx.imageSmoothingEnabled=false;mctx.drawImage(loaded,x,y,96,96,0,0,384,384);mctx.save();mctx.setTransform(4,0,0,4,-4*x,-4*y);overlays(mctx);mctx.restore();q('#cropcoords').textContent='Native crop: x='+x+'…'+(x+95)+', y='+y+'…'+(y+95)+'.';}
function paint(){ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,1280,720);if(loaded){ctx.drawImage(loaded,0,0);overlays(ctx);}else{ctx.fillStyle='#bdcbd6';ctx.font='24px system-ui';ctx.fillText('Loading original PNG…',40,60);}magnify();}
function step(d){const i=frames.findIndex(s=>s.id===frame.value);frame.value=frames[(i+d+frames.length)%frames.length].id;select();}
for(const c of [scope,cases,camera])c.addEventListener('change',choose);frame.addEventListener('change',select);model.addEventListener('change',()=>{metrics();paint();});joint.addEventListener('change',()=>{resetCenter();magnify();});q('#previous').addEventListener('click',()=>step(-1));q('#next').addEventListener('click',()=>step(1));for(const id of ['truth','prediction','bones','errors'])q('#'+id).addEventListener('change',paint);image.addEventListener('pointermove',e=>{if(!loaded)return;const r=image.getBoundingClientRect();center={x:(e.clientX-r.left)*1280/r.width,y:(e.clientY-r.top)*720/r.height};magnify();});choose();
</script></body></html>'''
