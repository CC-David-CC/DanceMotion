'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs');
const v=require('./review.js');let count=0;
function test(name,f){f();count++;console.log('PASS '+name);}
const frame={views:[{camera_id:'a',surface_samples:[[0,null],[1,null]]},{camera_id:'b',surface_samples:[[1,null],[0,null]]}]};
const samples=[{id:'x'},{id:'y'}],states=['exposed_sample','occluded_other_dancer','boundary_unresolved'];
test('order reverses display not records',()=>assert.deepEqual(v.select(frame,['a','b'],true).map(x=>x.camera_id),['b','a']));
test('one camera remains singleton',()=>assert.equal(v.select(frame,['b'],false).length,1));
test('zero views remain empty',()=>assert.deepEqual(v.select(frame,[],false),[]));
test('duplicate cameras rejected',()=>assert.throws(()=>v.select(frame,['a','a'],false)));
test('unknown camera rejected',()=>assert.throws(()=>v.select(frame,['c'],false)));
test('complementary exposure unions actual points',()=>assert.deepEqual(v.coverage(samples,frame.views,states),{x:['a'],y:['b']}));
test('empty selection supplies no evidence',()=>assert.deepEqual(v.coverage(samples,[],states),{x:[],y:[]}));
test('unresolved is not exposed',()=>assert.deepEqual(v.coverage([{id:'x'}],[{camera_id:'a',surface_samples:[[2,null]]}],states),{x:[]}));
test('unknown exposure refused',()=>assert.throws(()=>v.coverage(samples,[{camera_id:'a',surface_samples:[[0],[9]]}],states)));
test('missing mask refused',()=>assert.throws(()=>v.coverage(samples,[{camera_id:'a',surface_samples:[[0]]}],states)));
test('selection does not mutate source',()=>{const a=JSON.stringify(frame);v.select(frame,['a','b'],true);assert.equal(JSON.stringify(frame),a);});
test('clock starts on current sample',()=>assert.equal(v.frameIndex(0,25,.5,25,3),3));
test('half speed samples one frame per 80ms',()=>assert.equal(v.frameIndex(80,25,.5,25,0),1));
test('clock clamps endpoint',()=>assert.equal(v.frameIndex(10000,25,1,25,0),24));
test('invalid clock rejected',()=>assert.throws(()=>v.frameIndex(NaN,25,1,25,0)));
test('bad start rejected',()=>assert.throws(()=>v.frameIndex(0,25,1,25,25)));
if(process.argv[2]){
 const html=fs.readFileSync(process.argv[2],'utf8');const D=JSON.parse(html.split('<script id="DATA" type="application/json">')[1].split('</script>')[0]);
 test('actual generated diagnostic validates',()=>assert.equal(v.validate(D),D));
 for(let i=0;i<25;i++){
  const f=D.frames[i];
  test('sample '+(i+1)+' coverage matches Python witness contributors',()=>{
   const c=v.coverage(D.samples,f.views,D.states),row=D.timeline.samples[i];
   for(const w of D.witnesses)assert.deepEqual(c[w.sample_id],row.witnesses[w.sample_id].supporting_cameras);
  });
 }
 test('material witness not substituted',()=>{const d=structuredClone(D);d.witnesses[0].sample_index=999;assert.throws(()=>v.validate(d));});
 test('reordered source times rejected',()=>{const d=structuredClone(D);d.frames[1].time_seconds=d.frames[0].time_seconds;assert.throws(()=>v.validate(d));});
 test('incomplete five-view sample rejected',()=>{const d=structuredClone(D);d.frames[8].views.pop();assert.throws(()=>v.validate(d));});
}
console.log('STEP61_JAVASCRIPT_TESTS_PASS tests='+count);
