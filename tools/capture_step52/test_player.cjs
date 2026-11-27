'use strict';
const assert=require('node:assert/strict');
const api=require(process.argv[2]);
const cameras=['room_NE','room_NW','room_SW','room_SE'];
function make(count){
 const instances=Array.from({length:count},(_,i)=>({id:'dancer_'+String(i+1).padStart(3,'0')}));
 return {fps:25,cameras,recording_instances:{instances},frames:Array.from({length:25},(_,i)=>({capture_index:i,
   source_frame:701+4*i,source_time_seconds:7+i/25,images:cameras.map(camera_id=>({camera_id,
   source_frame:701+4*i,time_seconds:7+i/25,filename:`${camera_id}_${i}.png`,people:instances.map(p=>({id:p.id,joints:{}}))}))}))};
}
(async()=>{
 let n=0;
 for(let count=1;count<=10;count++)assert.equal(api.validate(make(count)).recording_instances.instances.length,count);n++;
 let v=make(2);v.frames[12].images[3].people.pop();assert.throws(()=>api.validate(v));n++;
 v=make(2);v.frames[12].images[3].people[1].id='other';assert.throws(()=>api.validate(v));n++;
 v=make(2);v.recording_instances.instances[1].id='dancer_001';assert.throws(()=>api.validate(v));n++;
 v=make(2);v.frames[12].images[2].people.reverse();assert.throws(()=>api.validate(v));n++;
 v=make(2);v.frames[12].images[2].time_seconds+=.04;assert.throws(()=>api.validate(v));n++;
 assert.throws(()=>api.validate(make(0)));assert.throws(()=>api.validate(make(11)));n++;
 const good=make(10);api.validate(good);
 const decoded=await api.loadFrame(good,24,async im=>{await new Promise(r=>setTimeout(r,3-cameras.indexOf(im.camera_id)));return im.filename;});
 const drawn=[];api.drawFrame(good,decoded,24,(c,bm,image,frame)=>drawn.push([c,bm,image.people.length,frame.source_frame]));
 assert.equal(drawn.length,4);assert.ok(drawn.every(r=>r[2]===10&&r[3]===797));n++;
 // Scene identities stay unchanged on a shared seek; no per-camera reassignment.
 for(const i of [24,0,12,8]){const seen=[];api.drawFrame(good,decoded,i,(c,bm,image)=>seen.push(image.people.map(p=>p.id)));
 assert.ok(seen.every(ids=>JSON.stringify(ids)===JSON.stringify(seen[0])));}n++;
 console.log('STEP52_PLAYER_CONTRACTS_PASS '+n+' checks; no native images or browser throughput claim');
})().catch(e=>{console.error(e);process.exitCode=1;});
