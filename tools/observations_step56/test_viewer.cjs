/* Execute with Node after outputs exist. This is a presentation-contract check, not a browser. */
'use strict';
const fs=require('fs'),assert=require('assert'),path=require('path');
const {snapshot,modelMetadata}=require('./review.js');
const root=process.argv[2];if(!root)throw new Error('Usage: node test_viewer.cjs PROJECT');
const html=fs.readFileSync(path.join(root,'renders/observations_step56/index.html'),'utf8');
const data=JSON.parse(html.match(/<script id="DATA" type="application\/json">([\s\S]*?)<\/script>/)[1]);
let checks=0;
for(const s of data.schedules.scenarios){
  for(let i=0;i<s.events.length;i++){
    const p=snapshot(data,s,i);assert.deepStrictEqual(p,data.reference_trace.scenarios[s.id][i]);checks++;
    const meta=modelMetadata(data,p);
    for(const row of [...meta.new_observations,...meta.histories.flatMap(x=>x.observations)]){
      assert.deepStrictEqual(Object.keys(row).sort(),['height','observation_token','stream_token','timestamp_s','width']);
      assert(row.timestamp_s<=p.timestamp_s);
    }
  }
}
const membership=data.schedules.scenarios.at(-1),p=snapshot(data,membership,17);
assert.strictEqual(p.new_observation_ids.length,0);assert.strictEqual(p.histories.length,4);
assert(p.histories.every(h=>h.newest_age_s>0));checks++;
assert.throws(()=>snapshot(data,membership,-1));assert.throws(()=>snapshot(data,membership,25));checks++;
const restored=snapshot(data,membership,20);assert.strictEqual(restored.new_observation_ids.length,4);checks++;
const copy=JSON.parse(JSON.stringify(membership));copy.events.forEach(e=>e.observation_ids.reverse());
assert.deepStrictEqual(snapshot(data,copy,20),restored);checks++;
console.log(`STEP56_VIEWER_CONTRACTS_PASS checks=${checks} (Node; no real browser interaction)`);
