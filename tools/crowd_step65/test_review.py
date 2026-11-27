"""Review binding and actual JavaScript behavior; no native-image quality claim."""
from __future__ import annotations

import copy
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from dm65_catalog import build_catalog, audit_catalog
from dm65_review import review_html
from test_catalog import make_fixture, load_modules, PATHS, FRAMES, CAMERAS, ACTORS


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.tags = []; self.scripts = []; self.script = None

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes); self.tags.append((tag, attrs))
        if tag == 'script': self.script = {'attributes': attrs, 'text': ''}

    def handle_data(self, value):
        if self.script is not None: self.script['text'] += value

    def handle_endtag(self, tag):
        if tag == 'script': self.scripts.append(self.script); self.script = None


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = load_modules(); cls.temp = tempfile.TemporaryDirectory(); root = Path(cls.temp.name)
        cls.base = make_fixture(root, cls.modules)
        f = cls.base
        cat, store, sup = build_catalog(root, f['source'], f['captures'], cls.modules, f['measurements'], PATHS)
        cls.proof = audit_catalog(cat, store, sup, f['design'], cls.modules)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def setUp(self): self.f = copy.deepcopy(self.base); self.report = copy.deepcopy(self.proof)

    def page(self):
        f = self.f
        return review_html(f['captures'], f['evidence'], f['plan'], f['design'], self.report, f['domains'])

    def test_complete_compact_review_and_no_derived_image_assets(self):
        page = self.page(); parser = PageParser(); parser.feed(page)
        data = json.loads(parser.scripts[0]['text'])
        self.assertEqual(len(data['frames']), 5); self.assertEqual(data['cameras'], CAMERAS); self.assertEqual(data['actors'], ACTORS)
        self.assertEqual(sum(len(frame['views']) for frame in data['frames']), 25)
        self.assertTrue(all(len(frame['subsets']) == 32 for frame in data['frames']))
        self.assertEqual(len(data['scenarios']), 4)
        self.assertEqual(len([1 for tag, attrs in parser.tags if tag == 'input' and attrs.get('type') == 'checkbox']), 5)
        self.assertEqual(len([1 for tag, _ in parser.tags if tag == 'canvas']), 0)
        self.assertTrue(all('src' not in script['attributes'] for script in parser.scripts))
        self.assertNotIn('joint_world_m', parser.scripts[0]['text'])
        self.assertIn('Overlapping components can bury samples', page)
        self.assertIn('not measure visible skin', page)
        self.assertIn('stored history does not make it currently exposed', page)
        self.assertIn('five-image timeline is a sparse sampling', page)

    def test_untrusted_labels_cannot_terminate_script_or_insert_html(self):
        attack = '</script><script>alert("bad")</script><img src=x onerror=bad()>&\u2028'
        self.report['temporal_scenarios'][0]['label'] = attack
        page = self.page(); parser = PageParser(); parser.feed(page)
        self.assertNotIn('<script>alert("bad")</script>', page)
        self.assertEqual(len(parser.scripts), 2)
        self.assertEqual(len([1 for tag, _ in parser.tags if tag == 'img']), 0)
        self.assertEqual(json.loads(parser.scripts[0]['text'])['scenarios'][0]['label'], attack)

    def test_measurement_target_plan_and_image_substitution_are_rejected(self):
        for change in ('state', 'target', 'plan', 'image_hash', 'world'):
            self.setUp()
            if change == 'state': next(iter(self.f['evidence'][701]['views'].values()))['surface_samples'][next(iter(self.f['plan']['samples']))]['state'] = 'outside_camera_domain'
            elif change == 'target':
                for capture in self.f['captures']: capture['annotations']['frames'][0]['people'][0]['joints_world_m']['joint_00'][0] += 1
            elif change == 'plan': self.f['plan']['samples'][next(iter(self.f['plan']['samples']))]['primitive'] = 'changed'
            elif change == 'image_hash': self.f['captures'][0]['annotations']['images'][0]['file']['sha256'] = 'f' * 64
            else: self.f['evidence'][701]['world_sample_id'] = 'other_world'
            with self.subTest(change=change), self.assertRaises(ValueError): self.page()

    def test_missing_actor_domain_subset_or_image_is_rejected(self):
        for change in ('domain', 'subset', 'image', 'proof_actor'):
            self.setUp()
            if change == 'domain': self.f['domains'][701][CAMERAS[-1]]['actors'].pop(ACTORS[-1])
            elif change == 'subset': self.report['frames'][0]['subsets'].pop()
            elif change == 'image': self.f['captures'][0]['annotations']['images'].pop()
            else: self.report['frames'][0]['subsets'][0]['per_actor'].pop()
            with self.subTest(change=change), self.assertRaises(ValueError): self.page()

    def test_image_paths_remain_original_project_relative_pngs(self):
        for path in ('../x.png', 'renders/../../x.png', '/tmp/x.png', 'https://example.test/x.png', 'renders/x.svg', 'renders/x.png?x=1'):
            self.setUp(); self.f['captures'][0]['annotations']['images'][0]['path'] = path
            with self.subTest(path=path), self.assertRaises(ValueError): self.page()

    def test_future_or_refreshed_history_is_not_displayed_as_valid(self):
        for change in ('future', 'age', 'current_coverage'):
            self.setUp(); packets = self.report['temporal_scenarios'][2]['packets']
            if change == 'future': packets[0]['histories'][0]['observation_ids'] = packets[-1]['histories'][0]['observation_ids'][-1:]
            elif change == 'age': packets[0]['histories'][0]['newest_age_s'] = 2.0
            else: packets[0]['current_coverage_sha256'] = 'wrong'
            with self.subTest(change=change), self.assertRaises(ValueError): self.page()

    def test_actual_javascript_selection_history_and_atomic_image_loading(self):
        node = shutil.which('node') or os.environ.get('CODEX_PRIMARY_RUNTIME_NODE')
        if not node or not os.path.isfile(node): self.skipTest('Node unavailable; Python review contracts still run')
        parser = PageParser(); parser.feed(self.page())
        harness = r'''
const vm=require("node:vm"),assert=require("node:assert/strict");
const input=JSON.parse(require("node:fs").readFileSync(0,"utf8")),data=JSON.parse(input.payload);
const ids={},boxes=data.cameras.map(camera=>({dataset:{camera},checked:true,callbacks:{},addEventListener(name,fn){this.callbacks[name]=fn;}}));
class Element{constructor(tag){this.tag=tag;this.children=[];this.textContent="";this.dataset={};this.attributes={};this.callbacks={};this.value="";}append(...v){this.children.push(...v);}replaceChildren(...v){this.children=v;}setAttribute(k,v){this.attributes[k]=v;}addEventListener(k,fn){this.callbacks[k]=fn;}}
const presets=["all","fixed","moving","none"].map(preset=>{const e=new Element("button");e.dataset.preset=preset;return e;});
let automatic=true,pending=[];
class FakeImage extends Element{constructor(){super("img");}set src(value){this._src=value;pending.push(this);if(automatic)queueMicrotask(()=>this.onload());}get src(){return this._src;}decode(){return Promise.resolve();}}
const document={getElementById(id){if(!ids[id]){const e=new Element("div");ids[id]=e;if(id==="review-data")e.textContent=input.payload;if(id==="actor-select")e.value=data.actors[0];if(id==="frame-select")e.value="0";if(id==="scenario-select")e.value="manual";}return ids[id];},
 createElement:tag=>new Element(tag),querySelectorAll:selector=>selector.startsWith("input")?boxes:presets};
const context=vm.createContext({document,Image:FakeImage,Promise,Error});vm.runInContext(input.script,context);
const settle=()=>new Promise(resolve=>setImmediate(resolve));
const text=e=>e.textContent+e.children.map(text).join("\n");
const currentImages=()=>ids["image-grid"].children.filter(e=>e.tag==="figure").map(e=>e.children[0]);
const inspect=(index,names)=>{const frame=data.frames[index],m=names.reduce((a,c)=>a+(1<<data.cameras.indexOf(c)),0);assert(ids["current-title"].textContent.includes("Frame "+frame.source_frame));assert(ids["current-target"].textContent.includes("10 complete actors · 320 joint targets"));assert.equal(currentImages().length,names.length);assert.equal(ids["coverage-body"].children.length,10);
 data.actors.forEach((actor,i)=>{const r=frame.subsets[String(m)].actors[actor],cells=ids["coverage-body"].children[i].children;assert.equal(cells[0].textContent,actor);assert.equal(Number(cells[2].textContent),r.exposed);assert.equal(Number(cells[3].textContent),r.unsupported);});
 names.forEach((camera,i)=>assert.equal(currentImages()[i].src,"../../"+frame.views[camera].path));};
(async()=>{
 await settle();inspect(0,data.cameras);
 for(let index=0;index<5;index++){ids["frame-select"].value=String(index);ids["frame-select"].callbacks.change();await settle();
  for(const preset of presets){preset.callbacks.click();await settle();const names=preset.dataset.preset==="all"?data.cameras:preset.dataset.preset==="fixed"?data.fixed_cameras:preset.dataset.preset==="moving"?data.cameras.filter(c=>!data.fixed_cameras.includes(c)):[];inspect(index,names);}
 }
 for(const spec of data.scenarios){ids["scenario-select"].value=spec.id;ids["scenario-select"].callbacks.change();await settle();
  for(let index=0;index<5;index++){ids["frame-select"].value=String(index);ids["frame-select"].callbacks.change();await settle();inspect(index,spec.packets[index].current_camera_ids);const content=text(ids["history-content"]);assert(content.includes(spec.packets[index].new_observation_ids.length+" actual images delivered"));
   if(spec.id==="delivery_5_4_1_0_5"&&index===3){assert.equal(currentImages().length,0);assert(content.includes("Received frames: 701, 725"));assert(content.includes("No current image delivered"));}
  }
 }
 ids["actor-select"].value=data.actors[9];ids["actor-select"].callbacks.change();assert.equal(ids["detail-body"].children.length,5);assert.equal(ids["support-timeline"].children.length,5);
 ids["support-timeline"].children[0].callbacks.click();await settle();inspect(0,data.cameras);
 presets[0].callbacks.click();await settle();boxes[0].checked=false;boxes[0].callbacks.change();await settle();inspect(0,data.cameras.slice(1));assert.equal(ids["scenario-select"].value,"manual");
 presets[0].callbacks.click();await settle();inspect(0,data.cameras);
 automatic=false;pending=[];ids["frame-select"].value="1";ids["frame-select"].callbacks.change();assert(ids["current-title"].textContent.includes("Frame 701"));const failed=pending.slice();failed[0].onerror();for(const image of failed.slice(1))image.onload();await settle();inspect(0,data.cameras);assert.equal(ids["frame-select"].value,"0");assert(ids["load-status"].textContent.includes("previous complete sample remains displayed"));
 pending=[];ids["frame-select"].value="1";ids["frame-select"].callbacks.change();const stale=pending.slice();pending=[];ids["frame-select"].value="2";ids["frame-select"].callbacks.change();const newest=pending.slice();for(const image of newest)image.onload();await settle();inspect(2,data.cameras);for(const image of stale)image.onload();await settle();inspect(2,data.cameras);
 assert.equal(vm.runInContext("JSON.stringify(DATA)",context),JSON.stringify(data));
 process.stdout.write("SELECTION_HISTORY_ATOMIC_FAILURE_AND_STALE_LOAD_CHECKS_PASSED\n");
})().catch(error=>{process.stderr.write(String(error.stack));process.exitCode=1;});
'''
        result = subprocess.run([node, '-e', harness], input=json.dumps({'payload': parser.scripts[0]['text'], 'script': parser.scripts[1]['text']}),
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('SELECTION_HISTORY_ATOMIC_FAILURE_AND_STALE_LOAD_CHECKS_PASSED', result.stdout)


if __name__ == '__main__': unittest.main(verbosity=2)
