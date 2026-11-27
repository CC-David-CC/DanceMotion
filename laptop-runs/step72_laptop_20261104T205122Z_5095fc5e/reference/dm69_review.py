"""Offline review of real Step69 predictions and their original fit images."""
from __future__ import annotations

import html
import json
from pathlib import Path

from dm69_data import read_json, require


def write_review(runroot, report):
    root = Path(runroot)
    result = root / 'results'
    verification = read_json(result / 'verification.json')
    require(verification['status'] == 'STEP69_FINAL_CHECKPOINT_VERIFIED', 'No completed checkpoint verification')
    experiment = read_json(root / 'input/experiment.json')
    truth = read_json(root / 'input/targets.json')
    sensors = read_json(root / 'input/sensors.json')
    predicted = read_json(result / 'predictions.json')
    ids = [row['sample_id'] for row in sensors]
    require(ids == [row['sample_id'] for row in truth['rows']] == [row['sample_id'] for row in predicted['rows']],
            'Review image/target/prediction order differs')
    per_image = verification['fit_metrics']['per_image']
    require(ids == [row['sample_id'] for row in per_image], 'Review metrics order differs')
    payload = {'names': experiment['joint_names'], 'edges': experiment['skeleton_edges'],
               'rows': [{'id': sid, 'image': '../input/' + sensor['image_path'],
                         'case': target['case'], 'frame': target['source_frame'],
                         'camera': target['camera_id'], 'truth': target['pixel_xy'],
                         'prediction': pred['pixel_xy'], 'metrics': metric}
                        for sid, sensor, target, pred, metric in zip(ids, sensors, truth['rows'], predicted['rows'], per_image)],
               'metrics': verification['fit_metrics'], 'initial': verification['initial_fit_metrics'],
               'baselines': verification['baselines'], 'goal': verification['fit_goal_met'],
               'runtime': verification['runtime'], 'parameters': verification['parameter_count']}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    status = 'Fit target reached' if verification['fit_goal_met'] else 'Fit target not reached'
    document = TEMPLATE.replace('__DATA__', encoded).replace('__STATUS__', html.escape(status))
    path = result / 'index.html'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(document)
    return path


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · Step69 image fit</title>
<style>
:root{color-scheme:dark;--bg:#0c141c;--card:#17232e;--line:#354757;--muted:#bac8d3;--truth:#ffb0dc;--pred:#76e6ec;--gold:#ffd087}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf4f8;font:16px/1.5 system-ui,sans-serif}main{max-width:1440px;margin:auto;padding:28px}
h1{font-size:clamp(26px,4vw,40px);line-height:1.2;margin:8px 0 12px}h2{font-size:23px;margin:0 0 12px}h3{font-size:18px;margin:0 0 10px}p{margin:8px 0 14px}.eyebrow{letter-spacing:.11em;text-transform:uppercase;font-size:13px;color:var(--pred)}.muted{color:var(--muted)}
.badge{display:inline-block;padding:6px 12px;border:1px solid var(--gold);border-radius:99px;color:var(--gold);margin:4px 0}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}.card,section{background:var(--card);border:1px solid var(--line);border-radius:13px;padding:20px}.card strong{display:block;font-size:26px;margin-top:8px;font-variant-numeric:tabular-nums}.card span{color:var(--muted);font-size:14px}
section{margin-bottom:20px}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:15px}button,select{font:inherit;background:#0c1721;border:1px solid #657d8e;color:#fff;padding:9px 12px;border-radius:7px}select{max-width:100%;flex:1;min-width:220px}button{cursor:pointer}button:hover{background:#263a49}input{accent-color:var(--pred)}label{white-space:nowrap}.truth{color:var(--truth)}.pred{color:var(--pred)}
canvas{display:block;width:100%;height:auto;background:#070d12;border-radius:8px;border:1px solid var(--line)}.below{display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap;margin-top:12px}.details{display:grid;grid-template-columns:1.2fr 1fr;gap:20px}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 11px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--muted)}td.num{text-align:right;font-variant-numeric:tabular-nums}code{overflow-wrap:anywhere;font-size:13px}footer{font-size:14px;color:var(--muted);padding:0 0 24px}.error{color:#ffb0b0}
@media(max-width:850px){main{padding:15px}.grid{grid-template-columns:repeat(2,1fr)}.details{grid-template-columns:1fr}.card,section{padding:15px}}@media(max-width:420px){.grid{grid-template-columns:1fr}.controls{gap:8px}}
</style></head><body><main>
<div class="eyebrow">DanceMotion / Step 69 / Same-image fitting diagnostic</div>
<h1>RGB to 32 projected joints</h1><div class="badge">__STATUS__</div>
<p class="muted">20 original images · 4 world states · 2 related motion episodes · 1 source family</p>
<p>Every image below was used by the optimizer. This page measures the fit and the checkpoint readback. It does not measure performance on new motion, new cameras, crowds, or real footage.</p>
<div class="grid" id="cards"></div>
<section><h2>Inspect each fitted image</h2>
<div class="controls"><button id="previous" type="button">Previous</button><select id="sample" aria-label="Fit image"></select><button id="next" type="button">Next</button></div>
<div class="controls"><label class="truth"><input id="truth" type="checkbox" checked> Projected target</label><label class="pred"><input id="prediction" type="checkbox" checked> Model prediction</label><label><input id="bones" type="checkbox" checked> Skeleton lines</label><label><input id="errors" type="checkbox"> Error segments</label></div>
<canvas id="image" width="1280" height="720" aria-label="Original camera image with optional target and prediction overlays"></canvas>
<div class="below"><span id="samplemetrics"></span><span class="muted">Original image: 1280 × 720 · Model input: 640 × 360</span></div>
<p class="muted">Toggle both overlays off to inspect the original PNG. Labels use continuous image-edge coordinates. All 32 geometric joint centers remain targets, including joints whose direct image evidence is ambiguous.</p>
<details><summary>Original observation identity</summary><code id="identity"></code></details>
</section>
<div class="details"><section><h2>Fit references</h2><div class="tablewrap"><table><thead><tr><th>Prediction</th><th>Mean px</th><th>Worst px</th></tr></thead><tbody id="references"></tbody></table></div>
<p class="muted">The global mean is a constant pose computed from these fit labels. The camera-specific mean also uses true camera IDs; those IDs are never CNN inputs. It shows how competitive camera-specific pose memorization can be.</p>
<h3>Declared target</h3><p>Mean error ≤ 2 native pixels and worst-joint error ≤ 8 native pixels after exactly 2,000 trajectory updates. A miss remains a result.</p>
<h3>Checkpoint recovery</h3><p>The first process saved model and Adam state at update 1,000, then calculated one reference update. A second process loaded that checkpoint, compared its repeated update 1,001, and continued to 2,000. A third process loaded the final checkpoint and reproduced its predictions.</p>
<p class="muted">The recovery control adds one duplicate optimizer update: 2,001 updates were executed across both workers. Reproducibility was checked within the recorded software and device environment.</p>
<h3>Runtime</h3><div id="runtime" class="muted"></div></section>
<section><h2>Error by joint</h2><p class="muted">Native-pixel Euclidean distance over all twenty fitted images.</p><div class="tablewrap"><table><thead><tr><th>Joint</th><th>Mean px</th><th>Worst px</th></tr></thead><tbody id="joints"></tbody></table></div></section></div>
<footer>The original source family remains unassigned. This diagnostic does not promote the sources to an approved training dataset. Primitive surface exposure was not converted into joint visibility or used to mask the loss. Inspect the returned JSON reports for per-image results, runtime, memory, input hashes, and process receipts.</footer>
</main><script>
'use strict';const D=__DATA__;
const q=s=>document.querySelector(s),fmt=x=>Number(x).toFixed(3);
function cell(text,cls){const e=document.createElement('td');e.textContent=text;if(cls)e.className=cls;return e;}
function addRow(target,label,m){const r=document.createElement('tr');r.append(cell(label),cell(fmt(m.mean_error_px),'num'),cell(fmt(m.max_error_px),'num'));q(target).append(r);}
const cards=[['Mean fit error',fmt(D.metrics.mean_error_px)+' px','All 640 projected joint observations'],['Worst joint error',fmt(D.metrics.max_error_px)+' px','No visibility masking'],['Global mean-pose reference',fmt(D.baselines.global_fit_mean_pose.mean_error_px)+' px','Same twenty images'],['Learned parameters',D.parameters.toLocaleString(),'Initialized from scratch']];
for(const [label,value,note] of cards){const e=document.createElement('div');e.className='card';const a=document.createElement('span'),b=document.createElement('strong'),c=document.createElement('span');a.textContent=label;b.textContent=value;c.textContent=note;e.append(a,b,c);q('#cards').append(e);}
addRow('#references','Initial random CNN',D.initial);addRow('#references','Global fit mean pose',D.baselines.global_fit_mean_pose);addRow('#references','Camera-specific fit mean pose',D.baselines.supervision_only_per_camera_mean_pose);addRow('#references','Final CNN',D.metrics);
for(const r of D.metrics.per_joint)addRow('#joints',r.joint_name,r);
const rt=q('#runtime');for(const line of ['PyTorch '+D.runtime.torch_version,'Device: '+D.runtime.device+(D.runtime.gpu?' · '+D.runtime.gpu.name:''),'Python: '+D.runtime.python_executable]){const p=document.createElement('p');p.textContent=line;rt.append(p);}
const picker=q('#sample');D.rows.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=(i+1)+' / '+D.rows.length+' · '+r.case+' · frame '+r.frame+' · '+r.camera;picker.append(o);});
const canvas=q('#image'),ctx=canvas.getContext('2d'),names=new Map(D.names.map((n,i)=>[n,i]));let loaded=null,serial=0;
function skeleton(points,color,kind){ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2;if(q('#bones').checked){ctx.beginPath();for(const [a,b] of D.edges){const x=points[names.get(a)],y=points[names.get(b)];ctx.moveTo(x[0],x[1]);ctx.lineTo(y[0],y[1]);}ctx.stroke();}for(const [x,y] of points){ctx.beginPath();if(kind==='target'){ctx.moveTo(x-4,y);ctx.lineTo(x+4,y);ctx.moveTo(x,y-4);ctx.lineTo(x,y+4);ctx.stroke();}else{ctx.arc(x,y,3,0,2*Math.PI);ctx.fill();}}}
function draw(){if(!loaded)return;const r=D.rows[Number(picker.value)];ctx.clearRect(0,0,1280,720);ctx.drawImage(loaded,0,0);if(q('#errors').checked){ctx.strokeStyle='#ffd087';ctx.lineWidth=1.5;ctx.beginPath();r.truth.forEach((a,i)=>{const b=r.prediction[i];ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);});ctx.stroke();}if(q('#truth').checked)skeleton(r.truth,'#ffb0dc','target');if(q('#prediction').checked)skeleton(r.prediction,'#76e6ec','prediction');}
function select(){const id=++serial,r=D.rows[Number(picker.value)];loaded=null;ctx.clearRect(0,0,1280,720);q('#identity').textContent=r.id;q('#samplemetrics').className='';q('#samplemetrics').textContent='Mean '+fmt(r.metrics.mean_error_px)+' px · worst '+fmt(r.metrics.max_error_px)+' px';const im=new Image();im.onload=()=>{if(id!==serial)return;loaded=im;draw();};im.onerror=()=>{if(id!==serial)return;q('#samplemetrics').className='error';q('#samplemetrics').textContent='Original PNG could not be loaded. Keep this page inside its run directory.';};im.src=r.image;}
picker.addEventListener('change',select);for(const id of ['truth','prediction','bones','errors'])q('#'+id).addEventListener('change',draw);q('#previous').onclick=()=>{picker.value=(Number(picker.value)+D.rows.length-1)%D.rows.length;select();};q('#next').onclick=()=>{picker.value=(Number(picker.value)+1)%D.rows.length;select();};select();
</script></body></html>'''
