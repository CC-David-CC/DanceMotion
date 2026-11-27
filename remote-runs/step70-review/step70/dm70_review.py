"""Offline comparison of the actual Step69 source and both Step70 branches.

The verifier owns all reported metrics. This module binds the display to its
ordered image/target/prediction records and does not recompute fit statistics.
"""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath


RUN_ORDER = ('baseline', 'control', 'lower_lr')
LABELS = {'baseline': 'Step69 source', 'control': 'Control · learning rate 0.001',
          'lower_lr': 'Lower rate · learning rate 0.0001'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_review(runroot, report):
    """Write results/index.html after the actual paired verifier has finished."""
    root = Path(runroot)
    result = root / 'results'
    reference = root / 'reference'
    verification = read(result / 'verification.json')
    require(verification['status'] == 'STEP70_PAIRED_CHECKPOINTS_VERIFIED',
            'Review requires completed paired checkpoint verification')
    require(set(verification['branches']) == {'control', 'lower_lr'}, 'Unexpected branch inventory')
    experiment = read(reference / 'input/experiment.json')
    targets = read(reference / 'input/targets.json')
    sensors = read(reference / 'input/sensors.json')
    require(experiment['source_size'] == [1280, 720]
            and experiment['input_size'] == [640, 360], 'Review image coordinate contract differs')
    ids = [row['sample_id'] for row in sensors]
    require(len(ids) == len(set(ids)) == 20 and ids == [r['sample_id'] for r in targets['rows']],
            'Review sensor/target association differs')
    names, edges = targets['joint_names'], targets['skeleton_edges']
    require(names == experiment['joint_names'] and edges == experiment['skeleton_edges']
            and len(names) == len(set(names)) == 32, 'Review joint contract differs')
    require(all(len(edge) == 2 and all(joint in names for joint in edge) for edge in edges),
            'Review skeleton references an unknown joint')
    require(all(len(row['pixel_xy']) == 32 and all(len(xy) == 2 for xy in row['pixel_xy'])
                for row in targets['rows']), 'Incomplete target joint inventory')
    cameras = experiment['camera_order']
    require(len(cameras) == len(set(cameras)) == 5, 'Expected the original five views')
    states = []
    for row in targets['rows']:
        value = {'case': row['case'], 'frame': row['source_frame']}
        if value not in states:
            states.append(value)
    require(len(states) == 4, 'Expected four original world states')
    selections = {(r['case'], r['source_frame'], r['camera_id']) for r in targets['rows']}
    require(selections == {(s['case'], s['frame'], c) for s in states for c in cameras},
            'Review camera/state grid is incomplete')
    predictions, runs = {}, {}
    paths = {'baseline': reference / 'results/predictions.json',
             'control': result / 'control/predictions.json',
             'lower_lr': result / 'lower_lr/predictions.json'}
    for name in RUN_ORDER:
        original = read(paths[name])
        require(original['normalization_width_px'] == 1280, 'Review prediction coordinate scale differs')
        require([r['sample_id'] for r in original['rows']] == ids,
                'Review prediction association differs: ' + name)
        require(all(len(r['pixel_xy']) == 32 and all(len(xy) == 2 for xy in r['pixel_xy'])
                    for r in original['rows']), 'Incomplete predicted joint inventory')
        predictions[name] = original['rows']
        verified = verification['baseline'] if name == 'baseline' else verification['branches'][name]
        require(type(verified['fit_goal_met']) is bool, 'Fit outcome must be explicit')
        metrics = verified['fit_metrics']
        require(metrics['joint_observations'] == 640
                and [r['sample_id'] for r in metrics['per_image']] == ids
                and [r['joint_name'] for r in metrics['per_joint']] == names,
                'Review metrics do not match the original observation/joint order')
        groups = verified['grouped_metrics']
        require(set(groups) == {'fixed', 'moving', 'distal_hands'}, 'Missing comparison groups')
        response = verified['within_camera_response']
        require(set(response) == set(cameras) and all(r['sample_count'] == 4 for r in response.values()),
                'Missing within-camera pose-variation measurements')
        runs[name] = {'label': LABELS[name], 'step': original['step'],
                      'fit_goal_met': verified['fit_goal_met'], 'metrics': metrics,
                      'grouped_metrics': groups, 'above_8px_count': verified['above_8px_count'],
                      'within_camera_response': response}
    samples = []
    for i, (sensor, target) in enumerate(zip(sensors, targets['rows'])):
        require((sensor['width'], sensor['height']) == (1280, 720), 'Review sensor dimensions differ')
        relative = sensor['image_path']
        path = PurePosixPath(relative)
        require(not path.is_absolute() and str(path) == relative and '..' not in path.parts
                and '\\' not in relative and path.parts[0] == 'images', 'Unsafe review image reference')
        require((reference / 'input' / relative).is_file(), 'Original review image missing')
        samples.append({'sample_id': ids[i], 'image': '../reference/input/' + relative,
                        'case': target['case'], 'frame': target['source_frame'], 'camera': target['camera_id'],
                        'truth': target['pixel_xy'],
                        'predictions': {name: predictions[name][i]['pixel_xy'] for name in RUN_ORDER},
                        'metrics': {name: runs[name]['metrics']['per_image'][i] for name in RUN_ORDER}})
    payload = {'names': names, 'edges': edges, 'cameras': cameras, 'states': states,
               'samples': samples, 'runs': runs, 'run_order': list(RUN_ORDER),
               'source_size': experiment['source_size'], 'input_size': experiment['input_size']}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    path = result / 'index.html'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(TEMPLATE.replace('__DATA__', encoded))
    return path


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · Step70 paired learning rates</title>
<style>
:root{color-scheme:dark;--bg:#0c141c;--card:#17232e;--line:#354757;--muted:#bac8d3;--target:#ffb0dc;--pred:#76e6ec;--source:#ffd087}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf4f8;font:16px/1.5 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:clamp(27px,4vw,40px);line-height:1.18;margin:8px 0 12px}h2{font-size:23px;margin:0 0 12px}h3{font-size:18px;margin:0 0 10px}p{margin:8px 0 14px}.eyebrow{letter-spacing:.1em;text-transform:uppercase;font-size:13px;color:var(--pred)}.muted{color:var(--muted)}.badge{display:inline-block;border:1px solid var(--line);border-radius:99px;padding:5px 12px;color:var(--muted);font-size:14px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:22px 0}.card,section{background:var(--card);border:1px solid var(--line);border-radius:13px;padding:20px}.card strong{display:block;font-size:27px;margin-top:6px;font-variant-numeric:tabular-nums}.card span{font-size:14px;color:var(--muted)}.card .outcome{display:block;margin-top:8px;color:var(--source)}.card .reached{color:var(--pred)}section{margin-bottom:20px}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:14px}.control{display:flex;flex-direction:column;gap:4px;flex:1;min-width:185px}.control span{font-size:13px;color:var(--muted)}button,select{font:inherit;background:#0c1721;border:1px solid #657d8e;color:#fff;padding:9px 12px;border-radius:7px}select{width:100%;max-width:100%}button{cursor:pointer}button:hover{background:#263a49}.toggle{white-space:nowrap}input{accent-color:var(--pred)}.target{color:var(--target)}.prediction{color:var(--pred)}.source{color:var(--source)}canvas{display:block;width:100%;height:auto;background:#070d12;border-radius:8px;border:1px solid var(--line)}#image{touch-action:pan-y}.below{display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;margin:12px 0}.inspection{display:grid;grid-template-columns:minmax(280px,384px) 1fr;gap:20px;margin-top:18px}.details{display:grid;grid-template-columns:1.2fr 1fr;gap:20px}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 11px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--muted)}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}code{font-size:13px;overflow-wrap:anywhere}.error{color:#ffb0b0}footer{font-size:14px;color:var(--muted);padding-bottom:24px}
@media(max-width:900px){main{padding:15px}.details{grid-template-columns:1fr}.card,section{padding:15px}.inspection{grid-template-columns:1fr}#magnifier{max-width:384px}}@media(max-width:650px){.cards{grid-template-columns:1fr}.control{min-width:100%}}
</style></head><body><main>
<div class="eyebrow">DanceMotion / Step 70 / Paired learning-rate experiment</div>
<h1>Does a lower learning rate recover the missed pose changes?</h1>
<span class="badge">Paired checkpoint readback verified</span>
<p class="muted">20 existing fit images · 4 saved world states · 2 related episodes · 1 source family</p>
<p>Both branches begin from the same Step69 model and Adam checkpoint. Each follows its declared update budget; the learning rate is the comparison. Every image shown here was used for fitting.</p>
<div class="cards" id="cards"></div>
<section><h2>Compare the original images</h2>
<div class="controls"><label class="control"><span>Prediction</span><select id="branch"></select></label><label class="control"><span>Camera</span><select id="camera"></select></label><label class="control"><span>Original world state</span><select id="state"></select></label></div>
<div class="controls"><button id="previous" type="button">Previous state</button><button id="next" type="button">Next state</button><label class="toggle target"><input id="truth" type="checkbox" checked> Projected targets</label><label class="toggle prediction"><input id="prediction" type="checkbox" checked> Selected prediction</label><label class="toggle source"><input id="source" type="checkbox"> Step69 source prediction</label><label class="toggle"><input id="bones" type="checkbox" checked> Skeleton lines</label><label class="toggle"><input id="errors" type="checkbox"> Error segments</label></div>
<canvas id="image" width="1280" height="720" aria-label="Original RGB with optional projected targets and actual model predictions"></canvas>
<div class="below"><span id="samplemetrics"></span><span class="muted">Native image: 1280 × 720 · Model input: 640 × 360</span></div>
<p class="muted">Toggle the overlays off to inspect the original PNG. The targets retain all 32 geometric joint centers, including joints with ambiguous image evidence. Overlays use the original continuous image-edge coordinates.</p>
<div class="inspection"><div><h3>Native-pixel magnifier</h3><canvas id="magnifier" width="384" height="384" aria-label="96 by 96 source pixel inspection window shown at four times size"></canvas><p class="muted">Move the pointer over the image. A 96 × 96 native-pixel window is shown at 4× with nearest-neighbor display. This crop is used only for inspection.</p></div><div><h3>Pose variation in this camera</h3><div id="cameraresponse"></div><p class="muted">These values compare mean-centered targets and predictions across the four saved world states in the selected camera. They describe pose variation in this fit set. They do not measure continuous tracking.</p><details><summary>Original observation identity</summary><code id="identity"></code></details></div></div>
</section>
<section><h2>Where the errors remain</h2><div class="tablewrap"><table><thead><tr><th>Checkpoint</th><th class="num">Fixed-view mean px</th><th class="num">Moving-view mean px</th><th class="num">Hands mean px</th><th class="num">Hands worst px</th><th class="num">All joints above 8 px</th></tr></thead><tbody id="groups"></tbody></table></div><p class="muted">The distal-hand group contains left/right wrists, palms and fingertips. Fixed views contain 16 images; the moving view contains 4. Group summaries are taken directly from the paired verifier.</p></section>
<div class="details"><section><h2>Within-camera pose response</h2><div class="tablewrap"><table><thead><tr><th>Camera</th><th class="num">Target variation RMS px</th><th class="num">Step69 gain</th><th class="num">Control gain</th><th class="num">Lower-rate gain</th></tr></thead><tbody id="response"></tbody></table></div><p class="muted">The aligned response gain is the dot product of centered target and prediction coordinates divided by target energy. A gain near zero indicates little response along the true pose changes. Read gain alongside pixel errors: a gain near one alone does not establish accurate predictions.</p><h3>Declared fit target</h3><p>Mean error ≤ 2 native pixels and maximum error ≤ 8 native pixels. The original Step69 outcome remains attached to its source checkpoint. Each branch has its own measured outcome; this page does not select or promote a winner.</p></section><section><h2>Error by joint</h2><p class="muted" id="jointheading"></p><div class="tablewrap"><table><thead><tr><th>Joint</th><th class="num">Mean px</th><th class="num">Worst px</th></tr></thead><tbody id="joints"></tbody></table></div></section></div>
<footer>All comparisons are resubstitution on the same twenty fit images. The two episodes retain one related source family and no held-out partition. Camera IDs are used only for review and grouping. Only RGB enters the CNN. See the JSON reports for checkpoint provenance, actual optimization budgets, runtime, numerical readback, and the complete comparison.</footer>
</main><script>
'use strict';const D=__DATA__;
const q=s=>document.querySelector(s),fmt=x=>x===null?'—':Number(x).toFixed(3);
const branch=q('#branch'),camera=q('#camera'),state=q('#state');
function addOption(select,value,label){const o=document.createElement('option');o.value=value;o.textContent=label;select.append(o);}
for(const name of D.run_order)addOption(branch,name,D.runs[name].label);branch.value='control';
for(const name of D.cameras)addOption(camera,name,name);
D.states.forEach((s,i)=>addOption(state,i,s.case+' · frame '+s.frame));
function cell(text,numeric){const e=document.createElement('td');e.textContent=text;if(numeric)e.className='num';return e;}
function row(target,values){const e=document.createElement('tr');values.forEach((v,i)=>e.append(cell(v,i>0)));q(target).append(e);}
for(const name of D.run_order){const r=D.runs[name],m=r.metrics,c=document.createElement('div');c.className='card';const title=document.createElement('span'),main=document.createElement('strong'),detail=document.createElement('span'),outcome=document.createElement('span');title.textContent=r.label+' · update '+r.step;main.textContent=fmt(m.mean_error_px)+' px mean';detail.textContent='Worst '+fmt(m.max_error_px)+' px · '+r.above_8px_count+' / 640 above 8 px';outcome.className='outcome'+(r.fit_goal_met?' reached':'');outcome.textContent=r.fit_goal_met?'Fit target reached':'Fit target not reached';c.append(title,main,detail,outcome);q('#cards').append(c);const g=r.grouped_metrics;row('#groups',[r.label,fmt(g.fixed.mean_error_px),fmt(g.moving.mean_error_px),fmt(g.distal_hands.mean_error_px),fmt(g.distal_hands.max_error_px),r.above_8px_count]);}
for(const c of D.cameras){const b=D.runs.baseline.within_camera_response[c];row('#response',[c,fmt(b.target_variation_rms_px),...D.run_order.map(n=>fmt(D.runs[n].within_camera_response[c].response_gain))]);}
const sampleMap=new Map(D.samples.map(r=>[JSON.stringify([r.case,r.frame,r.camera]),r]));
function selected(){const s=D.states[Number(state.value)];return sampleMap.get(JSON.stringify([s.case,s.frame,camera.value]));}
const canvas=q('#image'),ctx=canvas.getContext('2d'),zoom=q('#magnifier'),zc=zoom.getContext('2d');
const jointIndex=new Map(D.names.map((n,i)=>[n,i]));let loaded=null,serial=0,center=[640,360];
function skeleton(points,color,kind){ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2;if(q('#bones').checked){ctx.beginPath();for(const [a,b] of D.edges){const p=points[jointIndex.get(a)],r=points[jointIndex.get(b)];ctx.moveTo(p[0],p[1]);ctx.lineTo(r[0],r[1]);}ctx.stroke();}for(const [x,y] of points){ctx.beginPath();if(kind==='target'){ctx.moveTo(x-4,y);ctx.lineTo(x+4,y);ctx.moveTo(x,y-4);ctx.lineTo(x,y+4);ctx.stroke();}else if(kind==='source'){ctx.arc(x,y,4,0,2*Math.PI);ctx.stroke();}else{ctx.arc(x,y,3,0,2*Math.PI);ctx.fill();}}}
function magnify(){zc.clearRect(0,0,384,384);if(!loaded)return;const x=Math.max(0,Math.min(1280-96,Math.round(center[0]-48))),y=Math.max(0,Math.min(720-96,Math.round(center[1]-48)));zc.imageSmoothingEnabled=false;zc.drawImage(canvas,x,y,96,96,0,0,384,384);}
function draw(){ctx.clearRect(0,0,1280,720);if(!loaded){magnify();return;}const s=selected(),p=s.predictions[branch.value];ctx.drawImage(loaded,0,0);if(q('#errors').checked){ctx.strokeStyle='#ffd087';ctx.lineWidth=1.5;ctx.beginPath();s.truth.forEach((a,i)=>{const b=p[i];ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);});ctx.stroke();}if(q('#source').checked&&branch.value!=='baseline')skeleton(s.predictions.baseline,'#ffd087','source');if(q('#truth').checked)skeleton(s.truth,'#ffb0dc','target');if(q('#prediction').checked)skeleton(p,'#76e6ec','prediction');magnify();}
function describe(){const s=selected(),r=D.runs[branch.value],m=s.metrics[branch.value];q('#samplemetrics').className='';q('#samplemetrics').textContent='Selected image: mean '+fmt(m.mean_error_px)+' px · worst '+fmt(m.max_error_px)+' px';q('#identity').textContent=s.sample_id;q('#source').disabled=branch.value==='baseline';q('#joints').replaceChildren();q('#jointheading').textContent=r.label+' · all twenty fit images, highest mean error first.';for(const j of [...r.metrics.per_joint].sort((a,b)=>b.mean_error_px-a.mean_error_px))row('#joints',[j.joint_name,fmt(j.mean_error_px),fmt(j.max_error_px)]);const a=r.within_camera_response[camera.value],pane=q('#cameraresponse');pane.replaceChildren();for(const text of ['Camera: '+camera.value,'Target variation RMS: '+fmt(a.target_variation_rms_px)+' native px','Selected prediction variation RMS: '+fmt(a.predicted_variation_rms_px)+' native px','Aligned response gain: '+fmt(a.response_gain),'Centered residual squared error: '+fmt(a.centered_residual_sse_px2)+' px²']){const p=document.createElement('p');p.textContent=text;pane.append(p);}}
function selectImage(){const version=++serial,s=selected();loaded=null;describe();draw();const im=new Image();im.onload=()=>{if(version!==serial)return;loaded=im;draw();};im.onerror=()=>{if(version!==serial)return;q('#samplemetrics').className='error';q('#samplemetrics').textContent='The original PNG could not be loaded. Keep this page inside its complete run directory.';};im.src=s.image;}
branch.addEventListener('change',()=>{describe();draw();});camera.addEventListener('change',selectImage);state.addEventListener('change',selectImage);
for(const id of ['truth','prediction','source','bones','errors'])q('#'+id).addEventListener('change',draw);
q('#previous').onclick=()=>{state.value=(Number(state.value)+D.states.length-1)%D.states.length;selectImage();};q('#next').onclick=()=>{state.value=(Number(state.value)+1)%D.states.length;selectImage();};
canvas.addEventListener('pointermove',event=>{const rect=canvas.getBoundingClientRect();center=[(event.clientX-rect.left-canvas.clientLeft)*canvas.width/canvas.clientWidth,(event.clientY-rect.top-canvas.clientTop)*canvas.height/canvas.clientHeight];magnify();});selectImage();
</script></body></html>'''
