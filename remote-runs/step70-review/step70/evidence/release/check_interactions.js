'use strict';
// Browser API stubs exercise the generated script without inventing model output.
const fs = require('fs');
const vm = require('vm');
const path = require('path');
const assert = require('assert');
const base = __dirname;
class DrawingContext {
  constructor() { this.ops = []; }
  clearRect(...args) { this.ops = []; this.ops.push(['clearRect', ...args]); }
  drawImage(...args) { this.ops.push(['drawImage', ...args]); }
  beginPath() {}
  moveTo(...args) { this.ops.push(['moveTo', ...args]); }
  lineTo(...args) { this.ops.push(['lineTo', ...args]); }
  stroke() {}
  arc(...args) { this.ops.push(['arc', ...args]); }
  fill() {}
}
class Element {
  constructor(tag, id) { this.tag = tag; this.id = id; this.children = []; this.value = ''; this.listeners = {}; this.checked = false; this.context = new DrawingContext(); this.width = id === 'image' ? 1280 : 384; this.height = id === 'image' ? 720 : 384; this.clientWidth = this.width; this.clientHeight = this.height; this.clientLeft = 1; this.clientTop = 1; }
  append(...elements) { this.children.push(...elements); if (this.tag === 'select' && this.value === '') this.value = String(elements[0].value); }
  replaceChildren(...elements) { this.children = elements; }
  getContext(type) { assert.equal(type, '2d'); return this.context; }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.width + 2, height: this.height + 2 }; }
}
const ids = ['branch','camera','state','cards','groups','response','image','magnifier','truth','prediction','source','bones','errors','samplemetrics','identity','joints','jointheading','cameraresponse','previous','next'];
const nodes = Object.fromEntries(ids.map(id => [id, new Element(['branch','camera','state'].includes(id) ? 'select' : 'element', id)]));
for (const id of ['truth','prediction','bones']) nodes[id].checked = true;
const document = { querySelector: selector => { const found = nodes[selector.slice(1)]; assert(found, 'Unknown selector ' + selector); return found; }, createElement: tag => new Element(tag) };
class FakeImage { set src(value) { this._src = value; this.onload(); } get src() { return this._src; } }
const script = fs.readFileSync(path.join(base, 'generated_review.js'), 'utf8');
const context = vm.createContext({ document, Image: FakeImage, console, assert, nodes });
vm.runInContext(script, context);
const receipt = vm.runInContext(`(() => {
assert.equal(q('#cards').children.length, 3);
assert.equal(q('#groups').children.length, 3);
assert.equal(q('#response').children.length, 5);
let count=0;
for(const b of D.run_order) for(const c of D.cameras) for(let i=0;i<D.states.length;i++) {
 branch.value=b; camera.value=c; state.value=String(i); selectImage();
 const s=selected();
 assert(s); assert.equal(s.camera,c); assert.equal(s.case,D.states[i].case); assert.equal(s.frame,D.states[i].frame);
 assert.equal(loaded.src,s.image);
 assert.equal(q('#identity').textContent,s.sample_id);
 assert.equal(q('#source').disabled,b==='baseline');
 assert.equal(q('#joints').children.length,32);
 assert(q('#jointheading').textContent.startsWith(D.runs[b].label));
 assert(q('#samplemetrics').textContent.includes(fmt(s.metrics[b].mean_error_px)));
 assert.equal(ctx.ops.filter(op=>op[0]==='arc').length,32);
 assert.equal(zc.imageSmoothingEnabled,false);
 count++;
}
state.value='0';q('#previous').onclick();assert.equal(Number(state.value),3);
q('#next').onclick();assert.equal(Number(state.value),0);
for(const id of ['truth','prediction','source','bones','errors'])q('#'+id).checked=false;
draw();assert.deepEqual(ctx.ops.map(op=>op[0]),['clearRect','drawImage']);
q('#prediction').checked=true;draw();assert.equal(ctx.ops.filter(op=>op[0]==='arc').length,32);
q('#image').listeners.pointermove({clientX:-100,clientY:-100});
let zoomdraw=zc.ops.find(op=>op[0]==='drawImage');assert.equal(zoomdraw[2],0);assert.equal(zoomdraw[3],0);
q('#image').listeners.pointermove({clientX:5000,clientY:5000});
zoomdraw=zc.ops.find(op=>op[0]==='drawImage');assert.equal(zoomdraw[2],1280-96);assert.equal(zoomdraw[3],720-96);
return {status:'STEP70_REVIEW_INTERACTIONS_CHECKED',display_fixture_only:true,selection_combinations:count,checks:['All 60 branch/camera/state selections load the associated source PNG and authoritative image summary','Branch labels and 32-row joint tables update','Previous/next wrap at the four world states','All overlays can be hidden to retain only original RGB','Predicted joint count remains 32','Native-pixel magnifier uses nearest-neighbor display and clamps to original image bounds'],limitation:'DOM/canvas API stubs exercise actual generated JavaScript. No browser pixel rendering or model training is claimed.'};
})()`, context);
fs.writeFileSync(path.join(base,'interaction_receipt.json'),JSON.stringify(receipt,null,2)+'\n');
console.log(JSON.stringify(receipt,null,2));
