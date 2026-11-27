"""Execute production review JavaScript with explicit UI-only fixtures in Node.

No browser, real image decoder, capture, model inference, verification report,
or fabricated experiment review is involved. The fixture never leaves memory.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


EXPECTED_COUNTS = {"training": 320, "reserved": 160, "narrow_fit": 20,
                   "historical": 20, "all": 500}
MODELS = ("source", "narrow", "broad")
OFFSETS = {"source": [.125, -.25], "narrow": [1.5, -2.25], "broad": [-3.5, 4.25]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(bundle):
    experiment = json.loads((bundle / "experiment.json").read_text())
    selection = json.loads((bundle / "selection.json").read_text())
    targets = json.loads((bundle / "reference/input/targets.json").read_text())
    sensors = json.loads((bundle / "reference/input/sensors.json").read_text())
    originals = targets["rows"]
    assert len(originals) == len(sensors) == 20
    assert len(targets["joint_names"]) == 32
    lookup = {(r["case"], r["camera_id"], r["source_frame"]): r for r in originals}
    samples = []

    def add(case, camera, frame, role, narrow, reference, image, timestamp):
        sample_id = "UI_FIXTURE_ONLY_" + role + "_" + case + "_" + camera + "_" + str(frame)
        truth = [list(p) for p in reference["pixel_xy"]]
        samples.append({
            "ui_fixture_only": True, "id": sample_id, "image": image,
            "case": case, "camera": camera, "frame": frame, "role": role,
            "narrow": narrow, "truth": truth,
            "predictions": {name: [[x + OFFSETS[name][0], y + OFFSETS[name][1]]
                                    for x, y in truth] for name in MODELS},
            "metrics": {name: {"sample_id": sample_id, "mean_error_px": None,
                               "median_error_px": None, "max_error_px": None}
                        for name in MODELS},
            "identity": {"ui_fixture_only": True, "sample_id": sample_id,
                         "world_state_id": "UI_FIXTURE_WORLD_" + case + "_" + str(frame),
                         "source_time_s": timestamp, "image_path": image,
                         "image_sha256": "UI_FIXTURE_NO_IMAGE_BYTES_USED",
                         "nearest_training_pose_rms_m": None,
                         "coordinate_reference_sample_id": reference["sample_id"]},
        })

    for case in experiment["training_cases"] + experiment["reserved_cases"]:
        chosen = selection["cases"][case]
        role = "training" if chosen["role"] == "train" else "reserved"
        assert len(chosen["source_frames"]) == len(chosen["selected_timestamps_seconds"])
        for frame, timestamp in zip(chosen["source_frames"], chosen["selected_timestamps_seconds"]):
            for camera in experiment["camera_order"]:
                candidates = [r for r in originals if r["camera_id"] == camera]
                reference = lookup.get((case, camera, frame), candidates[len(samples) % len(candidates)])
                image = "../UI_FIXTURE_NOT_CAPTURED/" + case + "/" + camera + "_" + str(frame) + ".png"
                add(case, camera, frame, role, frame in chosen["narrow_source_frames"],
                    reference, image, timestamp)
    for sensor, target in zip(sensors, originals):
        assert sensor["sample_id"] == target["sample_id"]
        add(target["case"], target["camera_id"], target["source_frame"], "historical", False,
            target, "../reference/input/" + sensor["image_path"], target["timestamp_s"])
    assert len(samples) == len({r["id"] for r in samples}) == 500
    counts = {key: sum(key == "all" or (row["narrow"] if key == "narrow_fit" else row["role"] == key)
                       for row in samples) for key in EXPECTED_COUNTS}
    assert counts == EXPECTED_COUNTS
    unmeasured = {"mean_error_px": None, "median_error_px": None,
                  "p95_error_px": None, "max_error_px": None, "above_8px_count": None}
    models = {name: {"label": "UI FIXTURE ONLY: " + name,
                    "cohorts": {cohort: {"label": "UI FIXTURE ONLY: " + cohort,
                                         "sample_count": counts[cohort],
                                         "groups": {g: dict(unmeasured) for g in ("all", "fixed", "moving", "hands")}}
                                for cohort in ("reserved", "narrow_fit", "training", "historical")}}
              for name in MODELS}
    return {"ui_fixture_only": True,
            "fixture_description": "Frozen selection metadata; repeated original 20 coordinate arrays; explicit test offsets, not learned predictions; all scores unmeasured.",
            "fixture_prediction_offsets_px": OFFSETS,
            "samples": samples, "names": targets["joint_names"], "edges": targets["skeleton_edges"],
            "models": models, "model_order": list(MODELS),
            "cohort_order": ["reserved", "narrow_fit", "training", "historical"],
            "comparison": {"broad_minus_narrow_px": None}}


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = {}

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            assert values["id"] not in self.elements
            self.elements[values["id"]] = {"tag": tag, "attributes": values}


NODE_HARNESS = r'''
'use strict';
const fs = require('node:fs'), vm = require('node:vm');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const nodes = new Map(), pending = [], images = [];
class Context {
  constructor(canvas) {this.canvas=canvas;this.matrix=[1,0,0,1,0,0];this.stack=[];this.imageSmoothingEnabled=true;this.clearRect();}
  setTransform(...m) {this.matrix=m.slice();}
  clearRect() {this.draws=[];this.arcs=[];this.lines=[];this.text=[];this.pen=null;}
  save() {this.stack.push({matrix:this.matrix.slice(),strokeStyle:this.strokeStyle,fillStyle:this.fillStyle,lineWidth:this.lineWidth,globalAlpha:this.globalAlpha,imageSmoothingEnabled:this.imageSmoothingEnabled});}
  restore() {if(!this.stack.length)throw Error('Unbalanced canvas restore');Object.assign(this,this.stack.pop());}
  beginPath() {this.pen=null;}
  moveTo(x,y) {this.pen=[x,y];}
  lineTo(x,y) {this.lines.push({from:this.pen&&this.pen.slice(),to:[x,y],matrix:this.matrix.slice()});this.pen=[x,y];}
  stroke() {}
  fill() {}
  arc(x,y,r) {const [a,b,c,d,e,f]=this.matrix;this.arcs.push({native:[x,y],device:[a*x+c*y+e,b*x+d*y+f],matrix:this.matrix.slice(),radius:r});}
  drawImage(image,...args) {this.draws.push({src:image.src,args,matrix:this.matrix.slice(),smoothing:this.imageSmoothingEnabled});}
  fillText(...args) {this.text.push(args);}
}
class Element {
  constructor(tag,attrs={}) {
    this.tagName=tag.toUpperCase();this.attributes=attrs;this.id=attrs.id||'';this.children=[];this._text='';this._value='';this._classes=new Set();this.listeners={};this.checked=Object.hasOwn(attrs,'checked');
    this.width=Number(attrs.width||0);this.height=Number(attrs.height||0);this.rect={left:0,top:0,width:this.width,height:this.height};
    this.classList={add:(...a)=>a.forEach(v=>this._classes.add(v)),contains:v=>this._classes.has(v)};
    if(tag==='canvas')this.context=new Context(this);
  }
  get className(){return [...this._classes].join(' ');}
  set className(v){this._classes=new Set(String(v).split(/\s+/).filter(Boolean));}
  get textContent(){return this._text+this.children.map(c=>c.textContent).join('');}
  set textContent(v){this._text=v===null?'':String(v);this.children=[];}
  get value(){return this._value;}
  set value(v){const s=String(v);this._value=this.tagName==='SELECT'&&!this.children.some(o=>o.value===s)?'':s;}
  append(...items){for(const item of items){this.children.push(item);if(this.tagName==='SELECT'&&!this.children.some(o=>o.value===this._value))this._value=this.children[0].value;}}
  replaceChildren(...items){this.children=[];this._text='';if(this.tagName==='SELECT')this._value='';this.append(...items);}
  addEventListener(type,handler){(this.listeners[type]??=[]).push(handler);}
  dispatch(type,event={}){for(const handler of this.listeners[type]||[])handler.call(this,{target:this,currentTarget:this,...event});}
  getContext(kind){if(kind!=='2d'||!this.context)throw Error('Unsupported context');return this.context;}
  getBoundingClientRect(){return {...this.rect};}
}
for(const [id,description] of Object.entries(input.elements))nodes.set(id,new Element(description.tag,description.attributes));
class ImageFixture {
  constructor(){this.naturalWidth=1280;this.naturalHeight=720;this._src='';this.fired=false;images.push(this);}
  set src(value){this._src=String(value);pending.push(this);}
  get src(){return this._src;}
}
function fire(image,kind='load'){image.fired=true;const f=kind==='load'?image.onload:image.onerror;if(f)f();}
function flush(){while(pending.length){const im=pending.shift();if(!im.fired)fire(im);}}
const context=vm.createContext({
  document:{querySelector:selector=>{if(!selector.startsWith('#')||!nodes.has(selector.slice(1)))throw Error('Unknown selector '+selector);return nodes.get(selector.slice(1));},createElement:tag=>new Element(tag)},
  Image:ImageFixture,
  __UI_FIXTURE_JSON__:JSON.stringify(input.fixture),
  __flushImages:flush,__imageCount:()=>images.length,__pendingImages:()=>pending.splice(0),__fireImage:fire,
  __expectedCounts:input.expected_counts,
});
vm.runInContext(input.javascript,context,{filename:'dm72_review.production.js',timeout:15000});
const tests=String.raw`
const assert=(condition,message)=>{if(!condition)throw Error(message);};
const equal=(actual,expected,message)=>assert(JSON.stringify(actual)===JSON.stringify(expected),message+'; got '+JSON.stringify(actual)+' expected '+JSON.stringify(expected));
const close=(a,b,message)=>assert(Math.abs(a-b)<=1e-8,message+'; got '+a+' expected '+b);
const expected=JSON.parse(__UI_FIXTURE_JSON__),expectedById=new Map(expected.samples.map(s=>[s.id,s]));
const originalData=JSON.stringify(D),values=node=>node.children.map(c=>c.value),uniq=a=>[...new Set(a)];
const report={fixture_only:true,expected_counts:__expectedCounts,observed_counts:{},row_visits:0,unique_rows_selected:0,native_canvas_checks:0,magnifier_checks:0,identity_panel_checks:0};
const seen=new Set();
const trigger=(node,value)=>{node.value=String(value);assert(node.value===String(value),'Option unavailable '+value);node.dispatch('change');__flushImages();};
const cropExpected=()=>({x:Math.max(0,Math.min(1184,Math.floor(center.x)-48)),y:Math.max(0,Math.min(624,Math.floor(center.y)-48))});
function renderedPoints(sample){let p=[];if(q('#truth').checked)p.push(...sample.truth);if(q('#prediction').checked)p.push(...sample.predictions[model.value]);return p;}
function checkMagnifier(sample){
  const crop=cropExpected(),draw=mctx.draws.at(-1),p=renderedPoints(sample);
  assert(draw&&draw.src===sample.image,'Magnifier selected wrong source image');
  equal(draw.args,[crop.x,crop.y,96,96,0,0,384,384],'Magnifier source/destination mapping');
  equal(draw.matrix,[1,0,0,1,0,0],'Magnifier image transform');assert(draw.smoothing===false,'Magnifier must use nearest-neighbor sampling');
  equal(mctx.arcs.map(a=>a.native),p,'Magnifier changed native overlay coordinates');
  for(let i=0;i<p.length;i++){equal(mctx.arcs[i].matrix,[4,0,0,4,-4*crop.x,-4*crop.y],'Magnifier overlay matrix');close(mctx.arcs[i].device[0],4*(p[i][0]-crop.x),'Magnifier X mapping');close(mctx.arcs[i].device[1],4*(p[i][1]-crop.y),'Magnifier Y mapping');}
  equal(q('#cropcoords').textContent,'Native crop: x='+crop.x+'…'+(crop.x+95)+', y='+crop.y+'…'+(crop.y+95)+'.','Crop-coordinate label');
  assert(mctx.stack.length===0,'Unbalanced magnifier state');report.magnifier_checks++;
}
function checkImage(sample){
  const draw=ctx.draws.at(-1),p=renderedPoints(sample);
  assert(draw&&draw.src===sample.image,'Main canvas selected wrong image');equal(draw.args,[0,0],'Native image draw changed');equal(draw.matrix,[1,0,0,1,0,0],'Native image was transformed');
  equal(ctx.arcs.map(a=>a.native),p,'Main canvas changed native overlay coordinates');
  for(let i=0;i<p.length;i++){equal(ctx.arcs[i].matrix,[1,0,0,1,0,0],'Native overlay transform changed');equal(ctx.arcs[i].device,p[i],'Native overlay positions changed');}
  assert(ctx.stack.length===0,'Unbalanced native canvas state');report.native_canvas_checks++;checkMagnifier(sample);
}
function checkSelection(sample){
  assert(current===byId.get(sample.id),'Selection lost canonical object identity');equal(current.id,sample.id,'Wrong observation selected');equal(current.truth,sample.truth,'Target row binding');equal(current.predictions,sample.predictions,'Prediction row binding');
  equal(JSON.parse(q('#identity').textContent),sample.identity,'Identity/source JSON panel');
  equal(q('#selection').textContent,sample.case+' · '+sample.camera+' · frame '+sample.frame+' · '+sample.role,'Selection label');
  const metricRows=q('#imagemetrics').children;assert(metricRows.length===3,'Per-image metrics model count');
  equal(metricRows.map(r=>r.children[0].textContent),expected.model_order.map(n=>expected.models[n].label),'Per-image metric labels');
  equal(metricRows.filter(r=>r.classList.contains('active')).map(r=>r.children[0].textContent),[expected.models[model.value].label],'Metric checkpoint highlight');
  assert(q('#loaderror').textContent==='','Unexpected image error');report.identity_panel_checks++;checkImage(sample);
}
__flushImages();
equal([image.width,image.height],[1280,720],'Native canvas backing dimensions');equal([mag.width,mag.height],[384,384],'Magnifier backing dimensions');
equal(values(scope),['reserved','narrow_fit','training','historical','all'],'Record filter options');equal(values(model),expected.model_order,'Checkpoint options');equal(values(joint),expected.names,'Joint options');
assert(q('#cards').children.length===3&&q('#cohorts').children.length===12&&q('#groups').children.length===6,'Summary table/card row count');
const bindings=[['scope','change'],['model','change'],['case','change'],['camera','change'],['frame','change'],['joint','change'],['truth','change'],['prediction','change'],['bones','change'],['errors','change'],['previous','click'],['next','click'],['image','pointermove']];
for(const [id,event]of bindings)assert(q('#'+id).listeners[event]?.length===1,'Missing or duplicate event binding '+id+'/'+event);report.event_bindings_checked=bindings.length;
for(const role of ['training','reserved','narrow_fit','historical','all']){
  const pool=expected.samples.filter(s=>role==='all'||(role==='narrow_fit'?s.narrow:s.role===role));
  trigger(scope,role);equal(eligible().map(s=>s.id),pool.map(s=>s.id),'Filter inventory '+role);assert(pool.length===__expectedCounts[role],'Frozen cohort count '+role);report.observed_counts[role]=pool.length;
  equal(values(cases),uniq(pool.map(s=>s.case)),'Case dropdown '+role);
  for(const caseName of uniq(pool.map(s=>s.case))){
    trigger(cases,caseName);const sameCase=pool.filter(s=>s.case===caseName);equal(values(camera),uniq(sameCase.map(s=>s.camera)),'Camera dropdown');
    for(const cameraName of uniq(sameCase.map(s=>s.camera))){
      trigger(camera,cameraName);const ordered=sameCase.filter(s=>s.camera===cameraName).sort((a,b)=>a.frame-b.frame||a.role.localeCompare(b.role));
      equal(values(frame),ordered.map(s=>s.id),'Frame observation IDs');equal(frame.children.map(o=>o.textContent),ordered.map(s=>'Frame '+s.frame+' · '+s.role),'Source frame/role labels');
      for(const sample of ordered){trigger(frame,sample.id);checkSelection(sample);report.row_visits++;seen.add(sample.id);}
    }
  }
}
report.unique_rows_selected=seen.size;assert(seen.size===500&&report.row_visits===1020,'Incomplete selector traversal');
const anchor=expected.samples.find(s=>s.narrow);assert(anchor,'Missing fresh-anchor fixture');
trigger(scope,'all');trigger(cases,anchor.case);trigger(camera,anchor.camera);trigger(frame,anchor.id);
const anchorCanonical=byId.get(anchor.id);report.anchor_filter_checkpoint_checks=0;
for(const role of ['all','narrow_fit','all']){
  trigger(scope,role);assert(current===anchorCanonical,'Anchor changed when filtering');
  for(const name of expected.model_order){const before=__imageCount(),oldLoaded=loaded,oldCenter=JSON.stringify(center);trigger(model,name);assert(current===anchorCanonical&&loaded===oldLoaded&&__imageCount()===before,'Checkpoint toggle changed/reloaded the observation');assert(JSON.stringify(center)===oldCenter,'Checkpoint toggle moved the magnifier center');checkSelection(anchor);report.anchor_filter_checkpoint_checks++;}
}
report.anchor_id=anchor.id;
const frameList=frames.map(s=>s.id);trigger(frame,frameList[0]);q('#previous').dispatch('click');__flushImages();equal(frame.value,frameList.at(-1),'Previous button wrap');q('#next').dispatch('click');__flushImages();equal(frame.value,frameList[0],'Next button wrap');report.navigation_wrap_checked=true;
trigger(frame,anchor.id);report.joint_center_checks=0;
for(const name of expected.names){trigger(joint,name);equal([center.x,center.y],anchor.truth[expected.names.indexOf(name)],'Joint center uses target source pixels');checkMagnifier(anchor);report.joint_center_checks++;}
report.pointer_mapping_checks=0;
for(const rect of [{left:137,top:59,width:640,height:360},{left:11,top:23,width:960,height:540}]){
  image.rect=rect;
  for(const [x,y]of [[643.8,401.2],[0,0],[1279.9,719.9],[2,719.9],[1279.9,2]]){
    image.dispatch('pointermove',{clientX:rect.left+x*rect.width/1280,clientY:rect.top+y*rect.height/720});close(center.x,x,'Pointer X native mapping');close(center.y,y,'Pointer Y native mapping');checkMagnifier(anchor);report.pointer_mapping_checks++;
  }
}
const movedCenter=JSON.stringify(center),movedImage=loaded;trigger(model,'narrow');assert(JSON.stringify(center)===movedCenter&&loaded===movedImage,'Checkpoint toggle changed pointer-centered crop');checkImage(anchor);
q('#truth').checked=false;q('#truth').dispatch('change');checkImage(anchor);
q('#prediction').checked=false;q('#prediction').dispatch('change');checkImage(anchor);assert(ctx.arcs.length===0&&ctx.draws.length===1,'Overlay hiding did not retain original image');
q('#errors').checked=true;q('#errors').dispatch('change');assert(ctx.lines.length===32,'Error-segment count');for(let i=0;i<32;i++){equal(ctx.lines[i].from,anchor.truth[i],'Error origin');equal(ctx.lines[i].to,anchor.predictions[model.value][i],'Error destination');}
q('#errors').checked=false;q('#errors').dispatch('change');q('#truth').checked=true;q('#prediction').checked=true;q('#bones').checked=false;q('#bones').dispatch('change');assert(ctx.lines.length===0,'Skeleton-line toggle');checkImage(anchor);q('#bones').checked=true;q('#bones').dispatch('change');report.overlay_event_mapping_checked=true;
// Late image loads must not attach a previous PNG to the newly selected truth.
const ordered=frames.map(s=>s.id);assert(ordered.length>=2,'Need two records for image-load ordering');frame.value=ordered[0];frame.dispatch('change');const first=__pendingImages().at(-1);frame.value=ordered[1];frame.dispatch('change');const second=__pendingImages().at(-1);assert(first&&second,'Missing pending image fixtures');
__fireImage(first);assert(loaded===null&&current.id===ordered[1]&&ctx.draws.length===0,'Stale image entered current overlay');__fireImage(second);checkSelection(expectedById.get(ordered[1]));report.stale_image_load_rejected=true;
frame.value=ordered[0];frame.dispatch('change');const wrong=__pendingImages().at(-1);wrong.naturalWidth=640;wrong.naturalHeight=360;__fireImage(wrong);assert(loaded===null&&ctx.draws.length===0&&q('#loaderror').textContent.includes('Unexpected PNG dimensions'),'Wrong-dimension image was overlaid');report.wrong_dimension_image_rejected=true;
trigger(frame,anchor.id);checkSelection(anchor);
assert(JSON.stringify(D)===originalData,'Review interactions mutated source payload');report.source_payload_unchanged=true;
report.browser_executed=false;report.image_pixels_decoded=false;report.model_inference_performed=false;report.visual_render_quality_assessed=false;
report;
`;
const result=vm.runInContext(tests,context,{filename:'dm72_review.selector_mapping_checks.js',timeout:60000});
process.stdout.write(JSON.stringify(result));
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("checks.json"))
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError("Existing check report is not overwritten: " + str(output))
    source_paths = ("dm72_review.py", "selection.json", "experiment.json",
                    "reference/input/targets.json", "reference/input/sensors.json")
    before = {relative: sha(bundle / relative) for relative in source_paths}
    checker_sha256 = sha(__file__)
    source = bundle / "dm72_review.py"
    parsed = ast.parse(source.read_text())
    assignments = [node for node in parsed.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "TEMPLATE" for target in node.targets)]
    assert len(assignments) == 1
    template = ast.literal_eval(assignments[0].value)
    scripts = re.findall(r"<script>(.*?)</script>", template, flags=re.S)
    assert len(scripts) == 1 and scripts[0].count("__DATA__") == 1
    elements = Elements()
    elements.feed(template)
    test_data = fixture(bundle)
    node = shutil.which("node") or os.environ.get("CODEX_PRIMARY_RUNTIME_NODE")
    if not node:
        raise RuntimeError("Node is required for this functional JavaScript check")
    payload = {"elements": elements.elements, "fixture": test_data,
               "expected_counts": EXPECTED_COUNTS,
               "javascript": scripts[0].replace("__DATA__", "JSON.parse(__UI_FIXTURE_JSON__)")}
    completed = subprocess.run([node, "-e", NODE_HARNESS], input=json.dumps(payload, allow_nan=False),
                               text=True, capture_output=True, timeout=90, check=False)
    if completed.returncode:
        raise RuntimeError("Functional review check failed:\n" + completed.stderr[-16000:])
    results = json.loads(completed.stdout)
    assert results["observed_counts"] == EXPECTED_COUNTS
    assert before == {relative: sha(bundle / relative) for relative in source_paths}, "Source changed during UI checks"
    assert checker_sha256 == sha(__file__), "Checker source changed during execution"
    report = {
        "schema": "dancemotion.step72.review_ui_functional_checks.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checks_passed": True,
        "scope": "Production inline JavaScript executed in Node with a minimal DOM/canvas-call harness. This is a selector and coordinate-binding check, not a browser, image-rendering, GPU, or scientific-result verification.",
        "fixture": {"ui_fixture_only": True, "row_count": 500,
                    "fresh_metadata_from_frozen_selection": 480,
                    "historical_metadata_rows": 20,
                    "coordinate_arrays_borrowed_from_original_targets": 20,
                    "prediction_offsets_are_test_values_only": OFFSETS,
                    "all_score_values_are_null": True,
                    "fixture_or_review_page_written_to_disk": False,
                    "scientific_verification_report_fabricated": False},
        "source_sha256": before,
        "source_files_unchanged_during_execution": True,
        "check_source_sha256": checker_sha256,
        "inline_javascript_sha256": hashlib.sha256(scripts[0].encode()).hexdigest(),
        "node_version": subprocess.check_output([node, "--version"], text=True).strip(),
        "results": results,
        "limits": ["No real browser layout, CSS, accessibility, image decoding, or screenshot was tested.",
                   "The UI-only repeated coordinates and test offsets establish no pose accuracy, learning outcome, or reserved-performance result.",
                   "No dataset, checkpoint prediction file, verification.json, or experiment review HTML was created for this check."],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("STEP72_REVIEW_UI_FUNCTIONAL_CHECKS_PASSED " + str(output))


if __name__ == "__main__":
    main()
