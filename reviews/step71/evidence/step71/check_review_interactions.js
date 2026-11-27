'use strict';
// Actual Step71 payload with DOM/canvas API stubs, not browser pixel rendering.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const [scriptPath,receiptPath]=process.argv.slice(2);
const source=fs.readFileSync(scriptPath,'utf8');
const contexts=new Map();
class DrawContext {
  constructor(){this.reset();}
  reset(){this.arcs=[];this.lines=[];this.images=[];this.transforms=[];}
  clearRect(){this.reset();}
  setTransform(...a){this.transforms.push(a);}
  save(){} restore(){} beginPath(){} stroke(){} fill(){} fillText(){}
  moveTo(...a){this.lines.push(['move',...a]);}
  lineTo(...a){this.lines.push(['line',...a]);}
  arc(...a){this.arcs.push(a);}
  drawImage(...a){this.images.push(a);}
}
class Element {
  constructor(tag,id=''){this.tagName=tag;this.id=id;this.children=[];this.value='';this.textContent='';this.checked=false;this.disabled=false;this.listeners={};this.className='';this.classList={add:(value)=>{this.className+=' '+value;}};}
  append(...items){this.children.push(...items);}
  replaceChildren(...items){this.children=[...items];}
  addEventListener(name,callback){this.listeners[name]=callback;}
  getContext(){if(!contexts.has(this.id))contexts.set(this.id,new DrawContext());return contexts.get(this.id);}
  getBoundingClientRect(){return {left:10,top:20,width:640,height:360};}
}
const names=['scope','model','case','camera','frame','joint','image','magnifier','inventory','duplicates','cards','comparison','groups','imagemetrics','selection','identity','loaderror','previous','next','truth','prediction','bones','errors','cropcoords'];
const nodes=Object.fromEntries(names.map(name=>[name,new Element(['image','magnifier'].includes(name)?'canvas':'div',name)]));
for(const name of ['truth','prediction','bones'])nodes[name].checked=true;
class ImageStub {constructor(){this.naturalWidth=1280;this.naturalHeight=720;}set src(value){this._src=value;if(this.onload)this.onload();}get src(){return this._src;}}
const sandbox={document:{querySelector:selector=>{assert(selector.startsWith('#'));assert(nodes[selector.slice(1)],selector);return nodes[selector.slice(1)];},createElement:tag=>new Element(tag)},Image:ImageStub};
vm.createContext(sandbox);vm.runInContext(source,sandbox,{filename:scriptPath,timeout:30000});
const evaluate=expression=>vm.runInContext(expression,sandbox);
const plain=value=>JSON.parse(JSON.stringify(value));
const D=plain(evaluate('D'));
function fire(name,event='change',value){if(value!==undefined)nodes[name].value=String(value);assert(nodes[name].listeners[event],name+' '+event);nodes[name].listeners[event]({clientX:0,clientY:0});}
assert.strictEqual(D.samples.length,60);
assert.strictEqual(nodes.scope.value,'unused');assert.strictEqual(nodes.model.value,'control');
assert.strictEqual(nodes.cards.children.length,3);assert.strictEqual(nodes.comparison.children.length,9);assert.strictEqual(nodes.groups.children.length,6);
assert.strictEqual(nodes.scope.children.length,3);assert(!nodes.scope.children.some(option=>option.value==='unused_unique_rgb'));
let selections=0;const visited={all:new Set(),fit:new Set(),unused:new Set()};
for(const scope of ['all','fit','unused']){
  fire('scope','change',scope);
  const eligible=D.samples.filter(sample=>scope==='all'||sample.subset===scope);
  for(const sample of eligible){
    fire('case','change',sample.case);fire('camera','change',sample.camera);fire('frame','change',sample.sample_id);
    assert.strictEqual(evaluate('current.sample_id'),sample.sample_id);
    assert.strictEqual(nodes.identity.textContent,JSON.stringify(sample.identity,null,2));
    assert.strictEqual(evaluate('loaded.src'),sample.image);
    assert(nodes.frame.children.every(option=>eligible.some(s=>s.sample_id===option.value&&s.case===sample.case&&s.camera===sample.camera)));
    visited[scope].add(sample.sample_id);
    for(const model of D.model_order){
      fire('model','change',model);selections++;
      const native=contexts.get('image'),zoom=contexts.get('magnifier');
      assert.strictEqual(native.images.length,1);assert.strictEqual(native.arcs.length,64);
      assert.deepStrictEqual(native.arcs.slice(0,32).map(a=>a.slice(0,2)),sample.truth);
      assert.deepStrictEqual(native.arcs.slice(32).map(a=>a.slice(0,2)),sample.predictions[model]);
      assert.strictEqual(zoom.images.length,1);assert.strictEqual(zoom.arcs.length,64);
      const crop=plain(evaluate('cropBounds()'));
      assert(crop.x>=0&&crop.x<=1184&&crop.y>=0&&crop.y<=624);
      assert.deepStrictEqual(zoom.images[0].slice(1),[crop.x,crop.y,96,96,0,0,384,384]);
      assert(zoom.transforms.some(t=>JSON.stringify(t)===JSON.stringify([4,0,0,4,-crop.x*4,-crop.y*4])));
      assert.strictEqual(nodes.imagemetrics.children.length,3);
      D.model_order.forEach((condition,index)=>{
        const values=nodes.imagemetrics.children[index].children.map(cell=>cell.textContent),metrics=sample.metrics[condition];
        assert.deepStrictEqual(values,[D.models[condition].label,metrics.mean_error_px.toFixed(3),metrics.median_error_px.toFixed(3),metrics.max_error_px.toFixed(3)]);
      });
    }
  }
}
assert.strictEqual(selections,360);assert.strictEqual(visited.all.size,60);assert.strictEqual(visited.fit.size,20);assert.strictEqual(visited.unused.size,40);
const initialId=evaluate('current.sample_id');fire('next','click');fire('previous','click');assert.strictEqual(evaluate('current.sample_id'),initialId);
for(const name of ['truth','prediction','errors']){nodes[name].checked=false;fire(name);}
assert.strictEqual(contexts.get('image').arcs.length,0);assert.strictEqual(contexts.get('image').lines.length,0);assert.strictEqual(contexts.get('image').images.length,1);
assert.strictEqual(contexts.get('magnifier').arcs.length,0);assert.strictEqual(contexts.get('magnifier').lines.length,0);assert.strictEqual(contexts.get('magnifier').images.length,1);
nodes.truth.checked=true;fire('truth');assert.strictEqual(contexts.get('image').arcs.length,32);
nodes.truth.checked=false;fire('truth');nodes.prediction.checked=true;fire('prediction');assert.strictEqual(contexts.get('image').arcs.length,32);
nodes.bones.checked=false;fire('bones');assert.strictEqual(contexts.get('image').lines.length,0);
nodes.errors.checked=true;fire('errors');assert.strictEqual(contexts.get('image').lines.filter(a=>a[0]==='line').length,32);
for(const [x,y] of [[-1000,-1000],[2000,2000],[10,20],[650,380]]){
  nodes.image.listeners.pointermove({clientX:x,clientY:y});const crop=plain(evaluate('cropBounds()'));
  assert(crop.x>=0&&crop.x<=1184&&crop.y>=0&&crop.y<=624);
}
fire('joint','change','right_palm');const expected=plain(evaluate('current.truth[D.names.indexOf("right_palm")]'));
assert.deepStrictEqual(plain(evaluate('center')),{x:expected[0],y:expected[1]});
const result={schema:'dancemotion.step71.review_interactions.v1',status:'STEP71_ACTUAL_DATA_NAVIGATION_AND_DRAW_ARGUMENTS_CHECKED',
  actual_cpu_prediction_payload:true,display_fixture_learning_results:false,selection_combinations:selections,
  distinct_records:{all:visited.all.size,fit:visited.fit.size,unused:visited.unused.size},
  checks:['All60 explicit observation IDs selectable','All360 scope × eligible-record × checkpoint selections checked',
          'Native target/prediction coordinates passed unchanged to drawing calls','Selected image table matches authoritative CPU metrics',
          'Original native PNG references selected','All three metric subsets retained, while navigation keeps all40unused records',
          'Previous/next frame round trip','Both overlays and error segments hide to original RGB only',
          'Independent target/prediction/skeleton/error toggles','Native magnifier crop bounds and4× transform','Joint-centered magnifier'],
  optimizer_updates:0,model_forwards:0,browser_pixel_rendering:false,
  limitation:'DOM/canvas API stubs check state transitions and draw arguments; no browser rasterization or visual-quality claim.'};
fs.writeFileSync(receiptPath,JSON.stringify(result,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({status:result.status,selections}));
