'use strict';
const assert=require('node:assert/strict');
const {frameIndex,validate,loadFrame,drawFrame}=require(process.argv[2]);
const cameras=['room_NE','room_NW','room_SW','room_SE'];
const view={fps:25,cameras,frames:Array.from({length:25},(_,i)=>({capture_index:i,source_frame:301+4*i,
  source_time_seconds:3+i/25,images:cameras.map(camera_id=>({camera_id,source_frame:301+4*i,
  time_seconds:3+i/25,filename:`${camera_id}_${i}.png`}))}))};
(async()=>{
let tests=0;
assert.equal(frameIndex(0,25,1,25,0),0);assert.equal(frameIndex(39.9,25,1,25,0),0);
assert.equal(frameIndex(40,25,1,25,0),1);assert.equal(frameIndex(960,25,1,25,0),24);
assert.equal(frameIndex(1000,25,1,25,0),24);tests++;
assert.equal(frameIndex(80,25,.5,25,0),1);assert.equal(frameIndex(400,25,1,25,12),22);tests++;
for(const values of [[-1,25,1,25,0],[1,0,1,25,0],[1,25,1,25,25],[1,25,NaN,25,0]])assert.throws(()=>frameIndex(...values));tests++;
let bad=structuredClone(view);bad.frames[1].images[3].time_seconds=4;assert.throws(()=>validate(bad));tests++;
bad=structuredClone(view);bad.frames[1].images.pop();assert.throws(()=>validate(bad));tests++;
// Deliberately complete out of order. Promise ordering still binds every slot to its source image.
const resolved=[];const load=async i=>{await new Promise(r=>setTimeout(r,(3-cameras.indexOf(i.camera_id))%4));resolved.push(i.filename);return i.filename;};
const decoded=await loadFrame(view,24,load);assert.equal(decoded.length,4);assert.equal(decoded[3],'room_SE_24.png');tests++;
for(let i=0;i<25;i++){
 const batch=[];const row=drawFrame(view,await loadFrame(view,i,load),i,(c,bm,image,frame)=>batch.push({c,bm,source:frame.source_frame,time:image.time_seconds}));
 assert.equal(batch.length,4);assert.equal(new Set(batch.map(x=>x.source)).size,1);
 assert.equal(new Set(batch.map(x=>x.time)).size,1);assert.equal(row.source_frame,301+4*i);
}tests++;
await assert.rejects(()=>loadFrame(view,1,async image=>{if(image.filename==='room_NW_1.png')throw new Error('missing');return image.filename;}));tests++;
assert.throws(()=>drawFrame(view,decoded,25,()=>{}));tests++;
console.log('SEQUENCE_PLAYER_TESTS_PASS '+tests+' checks (Node; no native rendering)');
})().catch(e=>{console.error(e);process.exitCode=1;});
