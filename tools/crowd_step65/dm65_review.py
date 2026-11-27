"""Compact offline inspection of native images and already-audited evidence.

There is no image inference, ray classifier, temporal interpolation, or coverage
algorithm here. Camera selections use the exact subsets checked by Supervisor.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import html
import json
from pathlib import PurePosixPath


STATE_LABELS = {
    'exposed_sample': 'Exposed point',
    'occluded_same_part': 'Same part first',
    'occluded_same_dancer': 'Same dancer first',
    'occluded_other_dancer': 'Other dancer first',
    'occluded_environment': 'Environment first',
    'outside_camera_domain': 'Outside domain',
    'boundary_unresolved': 'Unresolved',
}


def _require(value, message):
    if not value: raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _path(value):
    _require(isinstance(value, str) and '\\' not in value and '?' not in value and '#' not in value, 'Invalid native image path')
    p = PurePosixPath(value)
    _require(not p.is_absolute() and p.parts and p.parts[0] == 'renders' and p.suffix.lower() == '.png'
             and all(part not in ('', '.', '..') for part in value.split('/')), 'Native PNG must remain project relative')


def _review_data(captures, measurements, plan, design, proof, domains):
    frames, cameras, actors = design['source_frames'], design['camera_order'], design['actor_ids']
    _require(proof.get('schema') == 'dancemotion.step65.catalog_coverage_proof.v1'
             and proof.get('status') == 'TEN_PERSON_TEMPORAL_CATALOG_VERIFIED', 'Missing accepted catalog/reader proof')
    _require(proof['observation_count'] == 25 and proof['subset_count'] == 160 and proof['complete_targets_preserved'] is True
             and proof['current_coverage_excludes_history'] is True, 'Incomplete camera-selection proof')
    _require(proof['material_plan_sha256'] == _digest(plan), 'Material plan differs from audited evidence')
    _require(set(measurements) == set(domains) == set(frames), 'Review measurement/domain frame inventory differs')
    images, truths = {}, {}
    for capture in captures:
        ann = capture['annotations']
        for truth in ann['frames']:
            f = truth['source_frame']
            _require(f in frames and (f not in truths or _digest(truth) == _digest(truths[f])), 'Native captures disagree on world truth')
            truths[f] = truth
        for image in ann['images']:
            key = (image['source_frame'], image['camera_id'])
            _require(key not in images, 'Duplicate review observation')
            _path(image['path']); images[key] = image
    _require(set(images) == {(f, c) for f in frames for c in cameras} and set(truths) == set(frames), 'Review lost an original image or time')
    _require([row['source_frame'] for row in proof['frames']] == frames, 'Proof frame order differs')
    counts_by_actor = Counter(address['owner_id'] for address in plan['samples'].values())
    _require(set(counts_by_actor) == set(actors), 'Material plan lost one of ten actors')
    output_frames, observation_map, stream_names = [], {}, {}
    for proof_frame in proof['frames']:
        f = proof_frame['source_frame']; truth = truths[f]; measured = measurements[f]
        _require(_digest(truth['people']) == proof_frame['complete_pose_sha256'] and
                 sorted(p['id'] for p in truth['people']) == sorted(actors) and all(len(p['joints_world_m']) == 32 for p in truth['people']),
                 'Complete review target differs from audited ten-person truth')
        _require(measured['world_sample_id'] == proof_frame['world_sample_id'] and measured['source_frame'] == f
                 and measured['time_seconds'] == truth['time_seconds'] == proof_frame['timestamp_s'], 'Evidence belongs to another world/time')
        _require(set(domains[f]) == set(cameras), 'Camera domain inventory differs')
        records = {r['camera_id']: r for r in measured['views'].values()}
        _require(len(records) == len(measured['views']) == 5 and set(records) == set(cameras), 'Measured camera inventory differs')
        view_proofs = {r['camera_id']: r for r in proof_frame['views']}
        _require(set(view_proofs) == set(cameras) and len(proof_frame['views']) == 5, 'Proof camera inventory differs')
        views = {}
        for camera in cameras:
            image, record, bound = images[(f, camera)], records[camera], view_proofs[camera]
            _require(image['file']['sha256'] == bound['png_sha256'] and record['observation_id'] == bound['observation_id']
                     and _digest(record) == bound['view_evidence_sha256'], 'Review image/evidence differs from audited observation')
            _require(set(record['surface_samples']) == set(plan['samples']), 'Missing material-point records')
            domain = domains[f][camera]
            _require(domain.get('schema') == 'dancemotion.actor_frustum_measurement.v1' and set(domain['actors']) == set(actors),
                     'Whole-mesh domain evidence lost an actor')
            per_actor = {}
            for actor in actors:
                counts = Counter(record['surface_samples'][sid]['state'] for sid, address in plan['samples'].items() if address['owner_id'] == actor)
                _require(set(counts) <= set(STATE_LABELS), 'Unknown stored surface state')
                relation = domain['actors'][actor]['relation']
                _require(relation in ('full', 'partial', 'outside', 'boundary_only'), 'Unknown measured frustum relation')
                per_actor[actor] = {'states': {state: counts[state] for state in STATE_LABELS}, 'frustum_relation': relation}
            views[camera] = {'path': image['path'], 'width': image['file']['width'], 'height': image['file']['height'],
                'sha256': bound['png_sha256'], 'observation_id': bound['observation_id'], 'stream_id': bound['stream_id'], 'actors': per_actor}
            observation_map[bound['observation_id']] = {'camera_id': camera, 'source_frame': f, 'timestamp_s': truth['time_seconds']}
            _require(bound['stream_id'] not in stream_names or stream_names[bound['stream_id']] == camera, 'Stream label changes over time')
            stream_names[bound['stream_id']] = camera
        subsets = {}
        oid_to_camera = {v['observation_id']: c for c, v in views.items()}
        for subset in proof_frame['subsets']:
            chosen = subset['selected_camera_ids']; mask = sum(1 << cameras.index(c) for c in chosen)
            _require(len(chosen) == len(set(chosen)) and str(mask) not in subsets, 'Duplicate/invalid camera selection proof')
            _require(subset['observation_ids'] == [views[c]['observation_id'] for c in chosen]
                     and subset['complete_pose_sha256'] == proof_frame['complete_pose_sha256'], 'Selection proof changed observation or target')
            values = {}
            _require([p['actor_id'] for p in subset['per_actor']] == actors, 'Selection summary lost an actor')
            for item in subset['per_actor']:
                actor = item['actor_id']; total = counts_by_actor[actor]
                exposed, unsupported, uncertain = (item[key] for key in ('exposed_sample_count', 'unsupported_sample_count', 'boundary_unresolved_sample_count'))
                _require(all(type(v) is int for v in (exposed, unsupported, uncertain)) and 0 <= exposed <= total
                         and unsupported == total - exposed and 0 <= uncertain <= unsupported
                         and item['material_sample_count'] == total, 'Invalid material-count summary')
                _require(set(item['contributing_observation_ids']) <= set(subset['observation_ids']), 'Contributor is not a selected current image')
                values[actor] = {'samples': total, 'exposed': exposed, 'unsupported': unsupported, 'unresolved': uncertain,
                    'contributors': [oid_to_camera[oid] for oid in item['contributing_observation_ids']]}
            subsets[str(mask)] = {'actors': values, 'coverage_sha256': subset['coverage_sha256'], 'observation_ids': subset['observation_ids']}
        _require(set(subsets) == {str(i) for i in range(32)}, 'Missing one of 32 audited view selections')
        output_frames.append({'source_frame': f, 'timestamp_s': truth['time_seconds'], 'views': views, 'subsets': subsets,
                              'complete_pose_sha256': proof_frame['complete_pose_sha256']})
    scenarios = []
    _require(len(proof['temporal_scenarios']) == 4, 'Missing bounded temporal scenarios')
    for scenario in proof['temporal_scenarios']:
        _require(scenario['history_limit'] == 3 and [p['source_frame'] for p in scenario['packets']] == frames, 'History/sample scope differs')
        packets = []
        for index, packet in enumerate(scenario['packets']):
            frame = output_frames[index]; chosen = packet['current_camera_ids']
            mask = sum(1 << cameras.index(c) for c in chosen); subset = frame['subsets'][str(mask)]
            _require(packet['timestamp_s'] == frame['timestamp_s'] and set(packet['new_observation_ids']) == set(subset['observation_ids'])
                     and packet['current_coverage_sha256'] == subset['coverage_sha256']
                     and packet['complete_pose_sha256'] == frame['complete_pose_sha256'], 'Temporal current evidence differs from actual selected views')
            for history in packet['histories']:
                _require(history['stream_token'] in stream_names and 1 <= len(history['observation_ids']) <= 3, 'Invalid recorded history')
                rows = [observation_map[oid] for oid in history['observation_ids']]
                _require(all(r['camera_id'] == stream_names[history['stream_token']] and r['timestamp_s'] <= frame['timestamp_s'] for r in rows),
                         'History contains a foreign or future observation')
                _require(history['newest_age_s'] == frame['timestamp_s'] - rows[-1]['timestamp_s'], 'History age was refreshed or changed')
            packets.append({'current_camera_ids': chosen, 'new_observation_ids': packet['new_observation_ids'], 'histories': packet['histories']})
        scenarios.append({'id': scenario['id'], 'label': scenario['label'], 'packets': packets})
    return {'frames': output_frames, 'cameras': cameras, 'fixed_cameras': design['fixed_camera_order'], 'actors': actors,
            'states': STATE_LABELS, 'scenarios': scenarios, 'observation_map': observation_map, 'stream_names': stream_names,
            'material_sample_count': len(plan['samples'])}


def review_html(captures, measurements_by_frame, surface_plan, design, proof, domains):
    """Return an offline page for renders/crowd_step65/index.html."""
    data = _review_data(captures, measurements_by_frame, surface_plan, design, proof, domains)
    esc = lambda value: html.escape(str(value), quote=True)
    encoded = json.dumps(data, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    encoded = encoded.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    camera_controls = ''.join('<label><input type="checkbox" data-camera="' + esc(camera) + '" checked> ' + esc(camera) + '</label>' for camera in data['cameras'])
    actor_options = ''.join('<option value="' + esc(actor) + '">' + esc(actor) + '</option>' for actor in data['actors'])
    frame_options = ''.join('<option value="' + str(i) + '">Frame ' + str(row['source_frame']) + '</option>' for i, row in enumerate(data['frames']))
    scenario_options = '<option value="manual">Manual current-view selection</option>' + ''.join('<option value="' + esc(s['id']) + '">' + esc(s['label']) + '</option>' for s in data['scenarios'])
    state_headers = ''.join('<th scope="col" title="' + esc(state) + '">' + esc(label) + '</th>' for state, label in STATE_LABELS.items())
    style = r'''
:root{color-scheme:dark;--bg:#101920;--panel:#192832;--line:#3b5362;--text:#edf3f5;--muted:#bccbd3;--accent:#83dfdf;--warm:#ffd098}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:28px 24px 50px}h1{font-size:clamp(28px,3.2vw,44px);line-height:1.15;margin:6px 0 12px}h2{font-size:21px;margin:0 0 10px}h3{font-size:16px;margin:0}p{margin:8px 0}.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}.intro{max-width:1100px;color:var(--muted)}a{color:var(--accent)}button,select{font:inherit;color:var(--text);background:#223b49;border:1px solid #68818e;border-radius:6px;padding:7px 10px}button{cursor:pointer}button:hover{background:#335466}button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid var(--accent);outline-offset:3px}input{accent-color:var(--accent)}.controls,.panel{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:16px;margin-top:20px}.control-line{display:flex;align-items:end;flex-wrap:wrap;gap:15px}.control-line label{display:flex;flex-direction:column;gap:5px;color:var(--muted);font-size:13px}.camera-controls{display:flex;gap:15px;flex-wrap:wrap;margin:17px 0 12px}.camera-controls label{font-size:14px}.presets{display:flex;gap:8px;flex-wrap:wrap}.presets button{font-size:13px}.status{color:var(--muted);font-size:13px;min-height:20px}.current{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:22px 0 12px}.current h2{margin:0}.current .target{font-size:14px;color:var(--accent)}.image-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}.image-card{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:9px;overflow:hidden}.image-card img{display:block;width:100%;height:auto;background:#080d11}.image-card figcaption{padding:10px 12px}.image-card .small{font-size:12px;color:var(--muted)}.empty{border:1px dashed var(--line);padding:25px;text-align:center;color:var(--muted)}.note{font-size:13px;color:var(--muted)}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;border:1px solid var(--line);padding:8px 10px;vertical-align:top}th{background:#233b48}td{font-variant-numeric:tabular-nums}td:first-child{white-space:nowrap}.count-table th{min-width:110px}.count-table td:last-child{min-width:210px}.detail-controls{display:flex;align-items:center;flex-wrap:wrap;gap:15px;margin:10px 0}.detail-controls label{font-size:14px}.detail-table th{min-width:95px}.detail-table th:first-child{min-width:165px}.timeline{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:15px 0}.timeline button{text-align:left;display:flex;flex-direction:column;padding:11px;gap:4px;font-size:14px}.timeline .time{font-size:12px;color:var(--muted)}.timeline button[aria-current="true"]{outline:2px solid var(--accent);background:#294b59}.history-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-top:12px}.history{padding:12px;background:#10222d;border:1px solid var(--line);border-radius:7px;font-size:13px}.history p{margin:4px 0}.history .age{color:var(--warm)}.current-label{color:var(--accent)}details{margin-top:18px}summary{color:var(--accent);cursor:pointer}.limits{color:var(--muted);font-size:14px}.limits li{margin:6px 0}footer{margin-top:25px;color:var(--muted);font-size:13px}noscript{display:block;border:1px solid var(--warm);padding:15px}code{overflow-wrap:anywhere}.error{color:#ffb7af}
@media(max-width:800px){main{padding:22px 12px 40px}.image-grid{grid-template-columns:1fr}.timeline{grid-template-columns:repeat(2,1fr)}.control-line label{width:100%}.control-line select{width:100%}.panel,.controls{padding:12px}}
'''
    script = r'''
"use strict";
const DATA=JSON.parse(document.getElementById("review-data").textContent),$=id=>document.getElementById(id);
const boxes=Array.from(document.querySelectorAll("input[data-camera]"));
let committed=null,requestToken=0;
function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
function mask(names){return names.reduce((value,name)=>value+(1<<DATA.cameras.indexOf(name)),0);}
function scenario(id){return DATA.scenarios.find(s=>s.id===id);}
function chooseNames(index,names,mode){return mode==="manual"?names:scenario(mode).packets[index].current_camera_ids;}
function setControls(state){$("frame-select").value=String(state.index);$("scenario-select").value=state.mode;for(const box of boxes)box.checked=state.names.includes(box.dataset.camera);}
function loadImage(camera,view,frame){return new Promise((resolve,reject)=>{const image=new Image();image.alt=`Original native RGB: ${camera}, source frame ${frame.source_frame}`;image.width=view.width;image.height=view.height;image.onload=()=>{Promise.resolve(typeof image.decode==="function"?image.decode():undefined).then(()=>resolve(image),reject);};image.onerror=()=>reject(new Error("Could not load "+camera+" at frame "+frame.source_frame));image.src="../../"+view.path;});}
function makeRow(values){const row=node("tr");values.forEach((value,index)=>{const item=node(index===0?"th":"td",String(value));if(index===0)item.scope="row";row.append(item);});return row;}
function paintDetails(){
 if(!committed)return;const state=committed,frame=DATA.frames[state.index],actor=$("actor-select").value;
 const body=$("detail-body");body.replaceChildren();
 for(const camera of DATA.cameras){const r=frame.views[camera].actors[actor];body.append(makeRow([camera,state.names.includes(camera)?"selected":"not selected",r.frustum_relation,...Object.keys(DATA.states).map(s=>r.states[s])]));}
 const timeline=$("support-timeline");timeline.replaceChildren();
 DATA.frames.forEach((f,index)=>{const names=chooseNames(index,state.names,state.mode),row=f.subsets[String(mask(names))].actors[actor];const button=node("button");button.type="button";button.setAttribute("aria-current",index===state.index?"true":"false");button.append(node("span","Frame "+f.source_frame),node("span",f.timestamp_s.toFixed(2)+" s · "+names.length+" selected views","time"),node("span",row.exposed+" of "+row.samples+" points exposed"));button.addEventListener("click",()=>request(index,state.names,state.mode));timeline.append(button);});
}
function paintHistory(state){
 const panel=$("history-content");panel.replaceChildren();
 if(state.mode==="manual"){panel.append(node("p","Manual selection checks current images only. Choose a delivery scenario to inspect received-image histories.","note"));return;}
 const packet=scenario(state.mode).packets[state.index],grid=node("div",undefined,"history-grid");
 panel.append(node("p",packet.new_observation_ids.length+" actual images delivered at this tick. Previous images retain their original timestamps.","note"));
 for(const history of packet.histories){const camera=DATA.stream_names[history.stream_token],rows=history.observation_ids.map(oid=>DATA.observation_map[oid]);const card=node("section",undefined,"history");card.append(node("h3",camera),node("p",state.names.includes(camera)?"Current image delivered":"No current image delivered",state.names.includes(camera)?"current-label":"age"),node("p","Received frames: "+rows.map(r=>r.source_frame).join(", ")),node("p","Newest image age: "+history.newest_age_s.toFixed(6)+" s","age"));grid.append(card);}
 panel.append(grid);
}
function paint(state,loaded){
 const frame=DATA.frames[state.index],subset=frame.subsets[String(mask(state.names))],grid=$("image-grid");
 grid.replaceChildren();
 state.names.forEach((camera,index)=>{const view=frame.views[camera],figure=node("figure",undefined,"image-card"),caption=node("figcaption");caption.append(node("h3",camera),node("p",DATA.fixed_cameras.includes(camera)?"Original fixed camera":"Moving camera · pose sampled at this original time","small"));const link=node("a","Open original PNG");link.href="../../"+view.path;link.target="_blank";link.rel="noopener";caption.append(link);figure.append(loaded[index],caption);grid.append(figure);});
 if(!state.names.length)grid.append(node("p","No current images selected. This is an empty input selection; the supervisor still retains ten complete actor targets.","empty"));
 $("current-title").textContent="Frame "+frame.source_frame+" · "+frame.timestamp_s.toPrecision(17)+" s";
 $("current-target").textContent=state.names.length+" current images · 10 complete actors · 320 joint targets";
 const body=$("coverage-body");body.replaceChildren();
 for(const actor of DATA.actors){const r=subset.actors[actor];body.append(makeRow([actor,r.samples,r.exposed,r.unsupported,r.unresolved,r.contributors.length?r.contributors.join(", "):"No selected view exposes a sampled point"]));}
 $("pose-binding").textContent=frame.complete_pose_sha256;
 paintDetails();paintHistory(state);
}
async function request(index,names,mode){
 const state={index,names:DATA.cameras.filter(c=>chooseNames(index,names,mode).includes(c)),mode};
 const token=++requestToken;setControls(state);$("load-status").textContent="Loading "+state.names.length+" original PNGs for frame "+DATA.frames[index].source_frame+"…";
 try{const frame=DATA.frames[index],loaded=await Promise.all(state.names.map(camera=>loadImage(camera,frame.views[camera],frame)));if(token!==requestToken)return;committed=state;paint(state,loaded);$("load-status").textContent="Current images and metadata committed together. No intermediate physical states are shown.";}
 catch(error){if(token!==requestToken)return;if(committed)setControls(committed);$("load-status").textContent=error.message+". The previous complete sample remains displayed; no substitute image was supplied.";}
}
$("frame-select").addEventListener("change",()=>request(Number($("frame-select").value),boxes.filter(b=>b.checked).map(b=>b.dataset.camera),$("scenario-select").value));
$("scenario-select").addEventListener("change",()=>request(Number($("frame-select").value),boxes.filter(b=>b.checked).map(b=>b.dataset.camera),$("scenario-select").value));
for(const box of boxes)box.addEventListener("change",()=>request(Number($("frame-select").value),boxes.filter(b=>b.checked).map(b=>b.dataset.camera),"manual"));
for(const button of document.querySelectorAll("button[data-preset]"))button.addEventListener("click",()=>{const preset=button.dataset.preset;const names=preset==="all"?DATA.cameras:preset==="fixed"?DATA.fixed_cameras:preset==="moving"?DATA.cameras.filter(c=>!DATA.fixed_cameras.includes(c)):[];request(Number($("frame-select").value),names,"manual");});
$("actor-select").addEventListener("change",paintDetails);
request(0,DATA.cameras,"manual");
'''
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>DanceMotion · Ten-person sampled camera review</title><style>' + style + '</style></head><body><main>'
        '<header><p class="eyebrow">DanceMotion · Step 65</p><h1>Ten actors, five sampled times</h1>'
        '<p class="intro">Inspect 25 native images from four fixed cameras and one moving camera over 0.96 seconds. '
        'Each time retains the original poses and identities of all ten recorded instances.</p>'
        '<p class="intro">Exposure counts refer to exact points on component meshes. Overlapping components can bury samples inside the assembled body. '
        'These counts do not measure visible skin, body area, or anatomical-joint visibility.</p></header>'
        '<section class="controls" aria-label="Current observation selection"><div class="control-line">'
        '<label>Original sample<select id="frame-select">' + frame_options + '</select></label>'
        '<label>Delivery scenario<select id="scenario-select">' + scenario_options + '</select></label></div>'
        '<div class="camera-controls">' + camera_controls + '</div><div class="presets">'
        '<button type="button" data-preset="all">All five</button><button type="button" data-preset="fixed">Four fixed</button>'
        '<button type="button" data-preset="moving">Moving only</button><button type="button" data-preset="none">No current images</button></div>'
        '<p id="load-status" class="status" role="status" aria-live="polite"></p></section>'
        '<section aria-label="Current native RGB"><div class="current"><h2 id="current-title">Loading the first sample</h2>'
        '<p id="current-target" class="target"></p></div><div id="image-grid" class="image-grid"></div>'
        '<p class="note">Original PNGs have no diagnostic overlays. A view outside an actor’s frustum can still contain shadows or indirect cues. '
        'An unselected view is not delivered as a current image.</p></section>'
        '<section class="panel"><h2>Current material-point support</h2><p class="note">Set union of measured exposed sample IDs from the selected current images. '
        'An unsupported point remains supervisor truth; stored history does not make it currently exposed. Unresolved counts are included within unsupported points.</p>'
        '<div class="table-wrap"><table class="count-table"><thead><tr><th scope="col">Actor identity</th><th scope="col">Material samples</th>'
        '<th scope="col">Exposed now</th><th scope="col">Unsupported now</th><th scope="col">Unresolved now</th><th scope="col">Current supporting cameras</th>'
        '</tr></thead><tbody id="coverage-body"></tbody></table></div></section>'
        '<section class="panel"><h2>One actor across cameras and time</h2><div class="detail-controls"><label for="actor-select">Recorded actor</label>'
        '<select id="actor-select">' + actor_options + '</select></div><div id="support-timeline" class="timeline" aria-label="Five sampled support summaries"></div>'
        '<p class="note">Each button is an original saved time. Changes are bracketed by these samples; no exact transition time or continuous visibility is inferred.</p>'
        '<div class="table-wrap"><table class="detail-table"><thead><tr><th scope="col">Camera</th><th scope="col">Selection</th>'
        '<th scope="col">Whole-mesh frustum relation</th>' + state_headers + '</tr></thead><tbody id="detail-body"></tbody></table></div>'
        '<p class="note">“Same part first” means a nearer triangle of the same rendered primitive blocks that particular material point. '
        'A visible region can contain hidden far-side points. The frustum relation is measured by clipping actual component triangles, independently of obstruction.</p></section>'
        '<section class="panel"><h2>Received-image history</h2><p class="note">At most three actually received samples per stream. '
        'Withholding is a declared input-delivery test. Restoration supplies the current image without backfilling withheld frames.</p>'
        '<div id="history-content"></div></section>'
        '<details><summary>Scope and evidence</summary><ul class="limits"><li>Ten optical instances reuse two related retained performances. '
        'This is one parent experiment with no independent training/test split.</li><li>Actor IDs, complete targets, exact camera samples, and material-point states are supervisor data. '
        'The sensor reader supplies original RGB bytes, timestamps, dimensions, and opaque routing tokens only.</li>'
        '<li>No new motion, interacting multi-person physics, learned tracking, model inference, or recovered pose is established.</li>'
        '<li>The five-image timeline is a sparse sampling of recorded time, not a densely captured video.</li></ul>'
        '<p class="note">Complete-target SHA-256 for the displayed time: <code id="pose-binding"></code></p>'
        '<p><a href="../../data/crowd_step65/report.json">Experiment report</a> · '
        '<a href="../../data/crowd_step65/catalog_proof.json">Camera-selection and temporal proof</a> · '
        '<a href="../capture_step65_fixed/index.html">Fixed capture evidence</a> · '
        '<a href="../capture_step65_moving/index.html">Moving capture evidence</a></p></details>'
        '<noscript>This offline inspector requires JavaScript. The linked capture pages and JSON reports remain available.</noscript>'
        '<footer>The same ten complete targets remain present when a person is obstructed, outside one camera, or receives no selected image evidence.</footer>'
        '</main><script id="review-data" type="application/json">' + encoded + '</script><script>' + script + '</script></body></html>')
