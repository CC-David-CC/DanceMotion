"""Offline review of frozen checkpoints on fit and previously unused frames.

The CPU evaluator owns all summaries. This renderer associates original PNGs,
targets, predictions and authoritative per-image metrics by observation ID.
It performs no model inference, optimizer update, or metric recomputation.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import struct


MODEL_ORDER = ('baseline', 'control', 'lower_lr')
MODEL_LABELS = {'baseline': 'Step69 checkpoint', 'control': 'Step70 control · 0.001',
                'lower_lr': 'Step70 lower rate · 0.0001'}
SUBSET_ORDER = ('fit', 'unused', 'unused_unique_rgb')
SUBSET_LABELS = {'fit': 'Original fit images', 'unused': 'All unused records',
                 'unused_unique_rgb': 'Unique unused RGB + targets'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_points(points, count, message):
    require(isinstance(points, list) and len(points) == count, message)
    require(all(isinstance(pair, list) and len(pair) == 2 and
                all(type(value) in (int, float) and math.isfinite(value) for value in pair)
                for pair in points), message)


def original_png(root, row):
    relative = row['image_path']
    name = PurePosixPath(relative)
    require(isinstance(relative, str) and not name.is_absolute() and str(name) == relative
            and '..' not in name.parts and '\\' not in relative and name.parts[0] == 'images',
            'Review requires an ordinary relative images/ path')
    path = root
    for part in name.parts:
        path /= part
        require(not path.is_symlink(), 'Review image path contains a symlink')
    require(path.is_file(), 'Original PNG missing: ' + relative)
    raw = path.read_bytes()
    require(raw[:8] == b'\x89PNG\r\n\x1a\n' and raw[12:16] == b'IHDR'
            and struct.unpack('>II', raw[16:24]) == (1280, 720),
            'Review requires the original native 1280 by 720 PNG')
    require(hashlib.sha256(raw).hexdigest() == row['png_sha256'], 'Original PNG bytes changed: ' + relative)
    return relative


def write_review(root, dataset, report, predictions):
    """Create root/index.html from the completed actual CPU evaluation.

    dataset is the evaluator's exported JSON record, with nested-list native
    targets. Predictions contain explicit ordered observation IDs. All summary
    values are copied from report, including the duplicate-sensitivity subset.
    """
    root = Path(root).resolve()
    require(root.is_dir(), 'Missing review output directory')
    require(report['status'] == 'FROZEN_CHECKPOINT_CPU_FRAME_DIAGNOSTIC_COMPLETE'
            and report['optimizer_updates'] == 0
            and report['independent_generalization_test'] is False
            and report['source_family_count'] == 1 and report['split_assignment'] == 'unassigned',
            'Review requires the completed, unchanged-scope frozen CPU diagnostic')
    require(predictions['schema'] == 'dancemotion.step71.frozen_cpu_predictions.v1'
            and predictions['normalization_width_px'] == 1280, 'Prediction coordinate contract differs')
    names = dataset['joint_names']
    edges = dataset['skeleton_edges']
    rows = dataset['rows']
    targets = dataset['targets_xy']
    ids = [row['sample_id'] for row in rows]
    require(len(ids) == len(set(ids)) and len(ids) == len(targets) and ids,
            'Duplicate or incomplete review observation identities')
    require(len(names) == len(set(names)) == 32 and names == predictions['joint_names'],
            'Review requires the original 32-joint mapping')
    require(all(len(edge) == 2 and all(name in names for name in edge) for edge in edges),
            'Unknown skeleton joint')
    require(all(row['subset'] in ('fit', 'unused') for row in rows), 'Unknown observation subset')
    require(len({(row['case'], row['source_frame'], row['camera_id']) for row in rows}) == len(rows),
            'Case, frame and camera must identify one observation')
    expected_ids = {subset: [row['sample_id'] for row in rows if row['subset'] == subset]
                    for subset in ('fit', 'unused')}
    require(all(expected_ids.values()), 'Both fit and unused observations are required')
    require(set(report['models']) == set(predictions['models']) == set(MODEL_ORDER),
            'Checkpoint inventory differs')
    model_payload, per_image, prediction_rows = {}, {}, {}
    unique_ids = None
    for model in MODEL_ORDER:
        predicted = predictions['models'][model]['rows']
        require([row['sample_id'] for row in predicted] == ids,
                'Prediction observation identities or order differ: ' + model)
        for row in predicted:
            finite_points(row['pixel_xy'], len(names), 'Incomplete predicted joint coordinates')
        prediction_rows[model] = predicted
        model_report = report['models'][model]
        require(model_report['native_fit_goal_met'] is False
                and type(model_report['cpu_fit_goal_met']) is bool,
                'The original failed-fit status must remain explicit')
        require(set(model_report['subsets']) == set(SUBSET_ORDER), 'Missing measured evaluation subsets')
        per_image[model] = {}
        model_payload[model] = {'label': MODEL_LABELS[model],
                                'native_fit_goal_met': model_report['native_fit_goal_met'],
                                'cpu_fit_goal_met': model_report['cpu_fit_goal_met'], 'subsets': {}}
        for subset in SUBSET_ORDER:
            measured = model_report['subsets'][subset]
            metrics = measured['fit_metrics']
            image_metrics = metrics['per_image']
            measured_ids = [row['sample_id'] for row in image_metrics]
            require(measured['sample_count'] == len(measured_ids) == len(set(measured_ids))
                    and metrics['joint_observations'] == len(measured_ids) * len(names),
                    'Metric observation inventory differs: ' + model + '/' + subset)
            if subset in expected_ids:
                require(measured_ids == expected_ids[subset], 'Metric identities differ from the displayed records')
                for item in image_metrics:
                    require(item['sample_id'] not in per_image[model], 'A metric observation belongs to both subsets')
                    per_image[model][item['sample_id']] = item
            else:
                require(set(measured_ids) <= set(expected_ids['unused'])
                        and [identity for identity in ids if identity in set(measured_ids)] == measured_ids,
                        'Unique-unused metrics reference missing or reordered records')
                if unique_ids is None:
                    unique_ids = measured_ids
                require(unique_ids == measured_ids, 'Checkpoints used different duplicate representatives')
            require(set(measured['grouped_metrics']) == {'fixed', 'moving', 'distal_hands'},
                    'Missing fixed, moving or hand summaries')
            # The evaluator is the single owner of these numerical summaries.
            model_payload[model]['subsets'][subset] = {
                'label': SUBSET_LABELS[subset], 'sample_count': measured['sample_count'],
                'metrics': {key: value for key, value in metrics.items()
                            if key not in ('per_image', 'per_joint', 'per_case', 'per_camera')},
                'grouped_metrics': measured['grouped_metrics'],
                'above_8px_count': measured['above_8px_count']}
        require(set(per_image[model]) == set(ids), 'Missing per-image metrics for displayed records')
    samples = []
    for i, row in enumerate(rows):
        finite_points(targets[i], len(names), 'Incomplete native target coordinates')
        samples.append({'sample_id': ids[i], 'image': original_png(root, row),
                        'case': row['case'], 'frame': row['source_frame'], 'camera': row['camera_id'],
                        'subset': row['subset'], 'truth': targets[i],
                        'predictions': {name: prediction_rows[name][i]['pixel_xy'] for name in MODEL_ORDER},
                        'metrics': {name: per_image[name][ids[i]] for name in MODEL_ORDER},
                        'identity': {key: row[key] for key in ('sample_id', 'world_sample_id', 'episode_id',
                                                              'original_image_path', 'png_sha256', 'decoded_rgb_sha256')}})
    payload = {'names': names, 'edges': edges, 'samples': samples, 'models': model_payload,
               'model_order': list(MODEL_ORDER), 'subset_order': list(SUBSET_ORDER),
               'counts': {'all': len(ids), 'fit': len(expected_ids['fit']), 'unused': len(expected_ids['unused']),
                          'unused_unique_rgb': len(unique_ids)},
               'source_size': [1280, 720], 'input_size': [640, 360]}
    encoded = json.dumps(payload, separators=(',', ':'), sort_keys=True, allow_nan=False).replace('<', '\\u003c')
    output = root / 'index.html'
    with output.open('x', encoding='utf-8') as stream:
        stream.write(TEMPLATE.replace('__DATA__', encoded))
    return output


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DanceMotion · Step71 frozen checkpoint review</title>
<style>
:root{color-scheme:dark;--bg:#0c141c;--card:#17232e;--line:#354757;--muted:#bdcbd6;--target:#ffb0dc;--pred:#76e6ec;--accent:#ffd087}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf4f8;font:16px/1.5 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:clamp(27px,4vw,40px);line-height:1.18;margin:7px 0 13px}h2{font-size:23px;line-height:1.25;margin:0 0 14px}h3{font-size:18px;margin:0 0 10px}p{margin:8px 0 14px}.eyebrow{font-size:13px;letter-spacing:.1em;text-transform:uppercase;color:var(--pred)}.muted{color:var(--muted)}.badge{display:inline-block;border:1px solid var(--line);border-radius:99px;padding:5px 12px;margin:0 5px 7px 0;color:var(--muted);font-size:14px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:20px 0}.card,section{background:var(--card);border:1px solid var(--line);border-radius:13px;padding:20px}.card strong{display:block;font-size:27px;line-height:1.2;font-variant-numeric:tabular-nums;margin-top:8px}.card .small{display:block;color:var(--muted);font-size:14px;margin-top:6px}.card .status{display:block;color:var(--accent);font-size:14px;margin-top:13px}section{margin-bottom:20px}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:14px}.control{display:flex;flex-direction:column;gap:4px;flex:1;min-width:160px}.control span{font-size:13px;color:var(--muted)}button,select{font:inherit;background:#0c1721;border:1px solid #657d8e;color:#fff;padding:9px 12px;border-radius:7px}select{width:100%}button{cursor:pointer}button:hover{background:#263a49}button:disabled{opacity:.45;cursor:default}.toggle{white-space:nowrap}input{accent-color:var(--pred)}.target{color:var(--target)}.prediction{color:var(--pred)}canvas{display:block;width:100%;height:auto;background:#070d12;border:1px solid var(--line);border-radius:8px}#image{touch-action:pan-y}.below{display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;margin:11px 0}.inspection{display:grid;grid-template-columns:minmax(280px,384px) 1fr;gap:22px;margin-top:20px}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 11px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}tr.active{background:#233d48}tr.groupstart td{border-top:2px solid #637888}code{font-size:13px;overflow-wrap:anywhere;white-space:pre-wrap}.error{color:#ffb0b0}.notice{border-left:3px solid var(--accent);padding-left:14px}footer{color:var(--muted);font-size:14px;padding:3px 0 24px}
@media(max-width:900px){main{padding:15px}.card,section{padding:15px}.inspection{grid-template-columns:1fr}#magnifier{max-width:384px}}@media(max-width:650px){.cards{grid-template-columns:1fr}.control{min-width:45%}}
</style></head><body><main>
<div class="eyebrow">DanceMotion / Step 71 / Frozen checkpoint CPU diagnostic</div>
<h1>How do the saved checkpoints handle unused frames?</h1>
<span class="badge">CPU inference · zero optimizer updates</span><span class="badge">One related source family</span>
<p class="muted" id="inventory"></p>
<p>The three saved checkpoints were evaluated on the original fit images and additional frames from the same two episodes. Every displayed observation retains its original PNG, projected targets and actual CPU predictions.</p>
<p class="notice">Unused frames are a within-family diagnostic. They are not an independent generalization test. The original Step69 and Step70 fit outcomes remain unchanged.</p>
<div class="cards" id="cards"></div>
<section><h2>Inspect every original observation</h2>
<div class="controls"><label class="control"><span>Records</span><select id="scope"></select></label><label class="control"><span>Checkpoint</span><select id="model"></select></label><label class="control"><span>Case</span><select id="case"></select></label><label class="control"><span>Camera</span><select id="camera"></select></label><label class="control"><span>Source frame</span><select id="frame"></select></label></div>
<div class="controls"><button id="previous" type="button">Previous frame</button><button id="next" type="button">Next frame</button><label class="toggle target"><input id="truth" type="checkbox" checked> Projected targets</label><label class="toggle prediction"><input id="prediction" type="checkbox" checked> Selected prediction</label><label class="toggle"><input id="bones" type="checkbox" checked> Skeleton lines</label><label class="toggle"><input id="errors" type="checkbox"> Error segments</label></div>
<canvas id="image" width="1280" height="720" aria-label="Original RGB with optional native target and frozen-checkpoint prediction overlays"></canvas>
<div class="below"><span id="selection"></span><span class="muted">Native PNG: 1280 × 720 · CNN input: 640 × 360</span></div>
<p id="loaderror" class="error" role="status"></p>
<p class="muted">Hide both point overlays and error segments to inspect the original RGB. All 32 geometric joint centers remain in scoring, including centers with ambiguous or occluded image evidence. Coordinates are continuous native image-edge pixels.</p>
<div class="inspection"><div><h3>Native-pixel magnifier</h3><label class="control"><span>Center on a target joint</span><select id="joint"></select></label><canvas id="magnifier" width="384" height="384" aria-label="96 native pixels enlarged four times with nearest-neighbor sampling"></canvas><p class="muted">Move over the image or select a joint. The 96 × 96 native-pixel window is displayed at 4× with nearest-neighbor sampling. This crop is used only for inspection.</p><p class="muted" id="cropcoords"></p></div><div><h3>CPU errors for this image</h3><div class="tablewrap"><table><thead><tr><th>Checkpoint</th><th class="num">Mean px</th><th class="num">Median px</th><th class="num">Worst px</th></tr></thead><tbody id="imagemetrics"></tbody></table></div><p class="muted">These summaries come directly from the CPU report. Changing the displayed checkpoint or overlays does not alter the source image or metric values.</p><details><summary>Original observation identity</summary><code id="identity"></code></details></div></div>
</section>
<section><h2>Fit images and unused frames</h2><div class="tablewrap"><table><thead><tr><th>Measured subset</th><th>Checkpoint</th><th class="num">Images</th><th class="num">Mean px</th><th class="num">Median px</th><th class="num">95th percentile px</th><th class="num">Worst px</th><th class="num">Joints &gt;8 px</th></tr></thead><tbody id="comparison"></tbody></table></div>
<p class="muted" id="duplicates"></p><p class="muted">The original fit target was mean ≤2 px and worst ≤8 px. Counts above 8 px remain descriptive on the unused frames; this review does not introduce a new acceptance gate or change a saved fit outcome.</p></section>
<section><h2>Fixed views, moving view and hands</h2><div class="tablewrap"><table><thead><tr><th>Measured subset</th><th>Checkpoint</th><th class="num">Fixed mean px</th><th class="num">Fixed worst px</th><th class="num">Moving mean px</th><th class="num">Moving worst px</th><th class="num">Hands mean px</th><th class="num">Hands worst px</th></tr></thead><tbody id="groups"></tbody></table></div><p class="muted">The hand group contains left/right wrists, palms and fingertips. Camera groups are used for evaluation only. RGB is the model input.</p></section>
<footer>Every fit and unused record remains available in the viewer. Checkpoints are frozen; no fitting, selection, promotion or budget extension occurs in this diagnostic. The related episodes retain one source family and an unassigned dataset split. The included JSON reports carry the input, checkpoint, environment and numerical readback evidence.</footer>
</main><script>
'use strict';const D=__DATA__;
const q=s=>document.querySelector(s),fmt=x=>x===null?'—':Number(x).toFixed(3);
const scope=q('#scope'),model=q('#model'),caseSelect=q('#case'),camera=q('#camera'),frame=q('#frame'),joint=q('#joint');
const image=q('#image'),mag=q('#magnifier'),ctx=image.getContext('2d'),mctx=mag.getContext('2d');
const indices=new Map(D.names.map((name,i)=>[name,i]));
const sampleById=new Map(D.samples.map(sample=>[sample.sample_id,sample]));
let current=null,loaded=null,request=0,center={x:640,y:360},currentFrames=[];
function option(select,value,label){const item=document.createElement('option');item.value=String(value);item.textContent=label;select.append(item);}
function replaceOptions(select,values,label){const previous=select.value;select.replaceChildren();for(const value of values)option(select,value,label(value));select.value=values.map(String).includes(previous)?previous:String(values[0]);}
function text(parent,tag,value,className){const element=document.createElement(tag);element.textContent=value;if(className)element.className=className;parent.append(element);return element;}
function cell(row,value,numeric=false){return text(row,'td',value,numeric?'num':'');}
function addRow(body,values,active=false,groupstart=false){const row=document.createElement('tr');if(active)row.classList.add('active');if(groupstart)row.classList.add('groupstart');values.forEach(value=>cell(row,value.text,value.numeric));body.append(row);return row;}
function label(value){return {text:value,numeric:false};}function number(value){return {text:fmt(value),numeric:true};}function integer(value){return {text:String(value),numeric:true};}
option(scope,'unused','Unused · '+D.counts.unused);option(scope,'fit','Fit · '+D.counts.fit);option(scope,'all','All records · '+D.counts.all);scope.value='unused';
for(const name of D.model_order)option(model,name,D.models[name].label);model.value='control';
for(const name of D.names)option(joint,name,name);joint.value='left_palm';
q('#inventory').textContent=D.counts.all+' capture records · '+D.counts.fit+' original fit images · '+D.counts.unused+' unused records ('+D.counts.unused_unique_rgb+' unique RGB + target pairs)';
q('#duplicates').textContent='All '+D.counts.unused+' unused records are primary observations. The unique-unused summary uses '+D.counts.unused_unique_rgb+' deterministic representatives of identical RGB and identical target groups. Shared initial frames appear in both related episodes; this sensitivity summary removes their duplicate weighting. The viewer still shows every record.';
for(const name of D.model_order){const item=D.models[name],s=item.subsets.unused,card=document.createElement('div');card.className='card';text(card,'h3',item.label);text(card,'span',s.sample_count+' unused records · CPU','small');text(card,'strong',fmt(s.metrics.mean_error_px)+' px mean');text(card,'span',fmt(s.metrics.max_error_px)+' px worst · '+s.above_8px_count+' joints above 8 px','small');text(card,'span','Original GPU fit goal: not met','status');text(card,'span','CPU readback on original fit images: '+(item.cpu_fit_goal_met?'goal met':'goal not met'),'small');q('#cards').append(card);}
for(const subset of D.subset_order){D.model_order.forEach((name,i)=>{const item=D.models[name].subsets[subset],m=item.metrics;addRow(q('#comparison'),[label(item.label),label(D.models[name].label),integer(item.sample_count),number(m.mean_error_px),number(m.median_error_px),number(m.p95_error_px),number(m.max_error_px),integer(item.above_8px_count)],false,i===0);});}
for(const subset of ['fit','unused']){D.model_order.forEach((name,i)=>{const item=D.models[name].subsets[subset],g=item.grouped_metrics;addRow(q('#groups'),[label(item.label),label(D.models[name].label),number(g.fixed.mean_error_px),number(g.fixed.max_error_px),number(g.moving.mean_error_px),number(g.moving.max_error_px),number(g.distal_hands.mean_error_px),number(g.distal_hands.max_error_px)],false,i===0);});}
function eligible(){return D.samples.filter(sample=>scope.value==='all'||sample.subset===scope.value);}
function unique(values){return [...new Set(values)];}
function choose(){const pool=eligible();replaceOptions(caseSelect,unique(pool.map(sample=>sample.case)),value=>value);const byCase=pool.filter(sample=>sample.case===caseSelect.value);replaceOptions(camera,unique(byCase.map(sample=>sample.camera)),value=>value);currentFrames=byCase.filter(sample=>sample.camera===camera.value).sort((a,b)=>a.frame-b.frame);replaceOptions(frame,currentFrames.map(sample=>sample.sample_id),value=>{const sample=sampleById.get(value);return 'Frame '+sample.frame+' · '+sample.subset;});selectSample();}
function resetCenter(){const point=current.truth[indices.get(joint.value)];center={x:point[0],y:point[1]};}
function showMetrics(){q('#imagemetrics').replaceChildren();for(const name of D.model_order){const measured=current.metrics[name];addRow(q('#imagemetrics'),[label(D.models[name].label),number(measured.mean_error_px),number(measured.median_error_px),number(measured.max_error_px)],name===model.value);}const position=currentFrames.findIndex(sample=>sample.sample_id===current.sample_id)+1;q('#selection').textContent=current.case+' · '+current.camera+' · frame '+current.frame+' · '+current.subset+' record · '+position+' of '+currentFrames.length+' frames in this view';q('#identity').textContent=JSON.stringify(current.identity,null,2);}
function selectSample(){current=sampleById.get(frame.value);showMetrics();resetCenter();loaded=null;const ticket=++request;paint();q('#loaderror').textContent='';const source=new Image();source.onload=()=>{if(ticket!==request)return;if(source.naturalWidth!==1280||source.naturalHeight!==720){q('#loaderror').textContent='Native PNG dimensions differ; no overlay displayed.';return;}loaded=source;paint();};source.onerror=()=>{if(ticket===request)q('#loaderror').textContent='Original PNG could not be loaded. Extract the complete review package and keep its images folder beside this page.';};source.src=current.image;q('#previous').disabled=q('#next').disabled=currentFrames.length<2;}
function skeleton(context,points,color){if(!q('#bones').checked)return;context.save();context.strokeStyle=color;context.globalAlpha=.72;context.lineWidth=1.3;context.beginPath();for(const [a,b] of D.edges){const pa=points[indices.get(a)],pb=points[indices.get(b)];context.moveTo(pa[0],pa[1]);context.lineTo(pb[0],pb[1]);}context.stroke();context.restore();}
function points(context,coordinates,color,outline){context.save();context.strokeStyle=color;context.fillStyle=color;context.lineWidth=1.25;for(const [x,y] of coordinates){context.beginPath();context.arc(x,y,outline?2.2:1.7,0,Math.PI*2);if(outline)context.stroke();else context.fill();}context.restore();}
function overlays(context){const predicted=current.predictions[model.value];if(q('#errors').checked){context.save();context.strokeStyle='#ffd087';context.lineWidth=.85;context.beginPath();current.truth.forEach((point,i)=>{context.moveTo(point[0],point[1]);context.lineTo(predicted[i][0],predicted[i][1]);});context.stroke();context.restore();}if(q('#truth').checked){skeleton(context,current.truth,'#ffb0dc');points(context,current.truth,'#ffb0dc',true);}if(q('#prediction').checked){skeleton(context,predicted,'#76e6ec');points(context,predicted,'#76e6ec',false);}}
function cropBounds(){return {x:Math.max(0,Math.min(1280-96,Math.floor(center.x)-48)),y:Math.max(0,Math.min(720-96,Math.floor(center.y)-48))};}
function magnify(){mctx.setTransform(1,0,0,1,0,0);mctx.clearRect(0,0,384,384);if(!loaded)return;const crop=cropBounds();mctx.imageSmoothingEnabled=false;mctx.drawImage(loaded,crop.x,crop.y,96,96,0,0,384,384);mctx.save();mctx.setTransform(4,0,0,4,-crop.x*4,-crop.y*4);overlays(mctx);mctx.restore();q('#cropcoords').textContent='Native crop x='+crop.x+'…'+(crop.x+95)+', y='+crop.y+'…'+(crop.y+95)+'.';}
function paint(){ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,1280,720);if(loaded){ctx.drawImage(loaded,0,0);overlays(ctx);}else{ctx.fillStyle='#bdcbd6';ctx.font='24px system-ui';ctx.fillText('Loading original PNG…',40,60);}magnify();}
function step(direction){const i=currentFrames.findIndex(sample=>sample.sample_id===frame.value);frame.value=currentFrames[(i+direction+currentFrames.length)%currentFrames.length].sample_id;selectSample();}
for(const control of [scope,caseSelect,camera])control.addEventListener('change',choose);frame.addEventListener('change',selectSample);model.addEventListener('change',()=>{showMetrics();paint();});joint.addEventListener('change',()=>{resetCenter();magnify();});q('#previous').addEventListener('click',()=>step(-1));q('#next').addEventListener('click',()=>step(1));for(const id of ['truth','prediction','bones','errors'])q('#'+id).addEventListener('change',paint);
image.addEventListener('pointermove',event=>{if(!loaded)return;const rect=image.getBoundingClientRect();center={x:(event.clientX-rect.left)*1280/rect.width,y:(event.clientY-rect.top)*720/rect.height};magnify();});
choose();
</script></body></html>'''
