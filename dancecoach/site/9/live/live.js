import {pairCameraSamples} from './pair-camera-samples.js';
import {availabilityBound,cameraFreshness} from './camera-freshness.js';
import {projectedArmRise} from './projected-arm.js';
import {repeatWristReview} from './repeat-wrist.js';
import {tapHeightRange,boardPlane,checkBoardGeometry,readCalibration,reconstructPoint,measureStereoArm,recentAlignedPair,bracketSamples,interpolateWrist} from './stereo-arm.js';
import {drawArmPoints, poseInspector} from './inspect-pose.js';
import {criterion,rehearsalProtocol,setTrackedPose,collectInterval,packMarkedRepetitions,resetIntervals,enablePhraseChat} from './intervals.js';
const el=id=>document.getElementById(id);
const status=document.querySelector('[role=status]');
el('pose').onchange=()=>{el('search-second').disabled=!el('pose').checked;};
const base='/dancecoach/private/rooms';
const params=new URLSearchParams(location.hash.slice(1));
const sender=params.has('key');
if(criterion && !sender){
  el('pose').checked=true;
  el('pose').onchange();
}
window.addEventListener('hashchange',()=>location.reload());
let room, stream, expiryTimer, run=0;
const recent=[[],[]];
const staleTimers=new Map();
const lastCameraReceipt=[null,null];
let pairAgeTimer;
let timingLog;
let roomFit=null,boardCount=0,boardBusy=false;
function boardControls(){
  el('fit-board').disabled=boardBusy || boardCount<9 || !(el('square-mm').valueAsNumber>0);
  el('clear-board').disabled=boardBusy || !boardCount;
  el('download-fit').disabled=boardBusy || !roomFit;
}
el('square-mm').oninput=()=>{roomFit=null;el('board-status').textContent=boardCount+' board poses · fit using the measured square edge.';boardControls();};
const wristImages=new Map();
const reviewedWrists=new Map();
const boardChecks=new Map(),floorPlanes=new Map();
function fitKey(fit){
  return JSON.stringify([fit.room,fit.camera_sources,fit.camera_sizes_wh,fit.intrinsics,fit.distortion,
    fit.camera1_to_camera2_rotation,fit.camera1_to_camera2_translation_mm,fit.square_mm]);
}
async function roomCalibration(forCheck=false){
  const file=el('stereo-fit').files[0];
  const fit=file?JSON.parse(await file.text()):roomFit;
  if(!fit)throw Error('Choose the fitted calibration JSON or fit these stationary cameras in this room.');
  if(!forCheck && boardChecks.get(fitKey(fit))?.passed===false)
    throw Error('The board check failed for this fit. Recheck a fresh pair or refit the cameras.');
  return fit;
}
async function boardAction(work){
  if(boardBusy)return;
  const generation=run;boardBusy=true;boardControls();
  try{await work(generation);}
  catch(error){if(generation===run)el('board-status').textContent=error.message;}
  finally{if(generation===run){boardBusy=false;boardControls();}}
}
el('download-fit').onclick=()=>{
  if(!roomFit)return;
  const url=URL.createObjectURL(new Blob([JSON.stringify(roomFit,null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download='room-calibration.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
el('clear-board').onclick=()=>boardAction(async generation=>{
  await api(base+'/'+room.id+'/board-pairs',room.viewer,{method:'DELETE'});
  if(generation!==run)return;
  floorPlanes.clear();boardCount=0;roomFit=null;el('stereo-fit').value='';el('board-status').textContent='Board poses cleared.';
});
el('fit-board').onclick=()=>boardAction(async generation=>{
  const square=el('square-mm').valueAsNumber;
  el('board-status').textContent='Fitting the cameras…';
  const response=await api(base+'/'+room.id+'/board-fit',room.viewer,{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({square_mm:square})});
  const fit=await response.json();
  if(generation!==run || el('square-mm').valueAsNumber!==square)return;
  readCalibration(fit,room.id,fit.camera_sizes_wh,fit.camera_sources);
  floorPlanes.clear();roomFit=fit;el('stereo-fit').value='';
  const check=fit.held_out;
  const state=boardChecks.get(fitKey(fit))?.passed===false?'Fit still needs a passing board check':'Fit active for this room';
  el('board-status').textContent=state+' · '+fit.training_pairs.length+' training poses · baseline '+
    fit.baseline_mm.toFixed(1)+' mm · held-out transfer RMS '+check.camera2_transfer_rms_px.toFixed(2)+' px · '+
    (check.triangulated_edge_mean_abs_error_mm===null?'no adjacent held-out edges':
    'mean absolute square-edge error '+check.triangulated_edge_mean_abs_error_mm.toFixed(2)+' mm')+'.';
});
function newTimingLog(){
  const setup=criterion;
  return {version:1,planned_camera_count:setup?.camera_count,rehearsal_wrist:setup?.side,rehearsal_unit:setup?.unit,pose_producers:[],protocol:rehearsalProtocol,sensor_exposure_latency:'unknown',
    sampling:'phone browser draw time mapped to server room clock',observations:[[],[]],phrase_questions:[]};
}
const windows=[[],[]], conversations=[[],[]];
const requests=[null,null];
let busy=false;
let questionRequest;
function clearDiscussion(){
  for(const slot of [1,2])setTrackedPose(slot,null);
  resetIntervals();
  floorPlanes.clear();boardChecks.clear();roomFit=null;boardCount=0;boardBusy=false;el('stereo-fit').value='';el('board-status').textContent='';boardControls();
  wristImages.clear();reviewedWrists.clear();el('manual-measurements').replaceChildren();el('manual-history').hidden=true;
  questionRequest?.abort();
  requests.fill(null);busy=false;el('change').value='';renderRequest();
  for(const list of [...recent,...windows,...conversations]) list.length=0;
  el('answers').replaceChildren();el('evidence').hidden=true;
  el('evidence').querySelector('canvas').width=0;
  el('discussion').hidden=true;el('chat-status').textContent='';
  el('chat').reset();el('chat').querySelector('button').disabled=false;
}
el('camera').hidden=!sender;
el('viewer').hidden=sender;
if(sender && ['1','2'].includes(params.get('slot')))document.querySelector('h1').textContent='Camera '+params.get('slot');
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function api(url,key,options={}) {
  const headers=new Headers(options.headers);
  if(key) headers.set('Authorization','Bearer '+key);
  let response;
  try {response=await fetch(url,{...options,headers,cache:'no-store'});}
  catch(error){if(error.name==='TypeError')error.retryRoomRequest=true;throw error;}
  if(response.status===409 || response.status===422 || response.status===429){
    const problem=await response.json().catch(()=>null);
    if(typeof problem?.detail==='string')throw Error(problem.detail);
  }
  if(!response.ok){
    const error=Error('Room request failed ('+response.status+').');
    error.retryRoomRequest=response.status>=500;
    throw error;
  }
  return response;
}
async function calibrate(path,key,signal) {
  let best;
  for(let i=0;i<3;i++){
    const start=performance.now();
    const {room_ms}=await (await api(path+'/clock',key,{signal})).json();
    const end=performance.now(), error=(end-start)/2;
    if(!best || error<best.error) best={offset:room_ms-(start+end)/2,error,at:end};
  }
  return best;
}
function rehearsalWristMeasurable(pose,match,width,height){
  const side=timingLog.rehearsal_wrist;
  if(!side || !pose || pose.error)return null;
  const points=match?.points??(pose.detected_up_to_two===1?pose.points:null);
  return !!points && (timingLog.rehearsal_unit==='arm_lengths'
    ? projectedArmRise(points,side,width,height)!==null
    : !!(points[side+'_shoulder'] && points[side+'_wrist']));
}
function rehearsalFrameStatus(timing){
  const side=timingLog.rehearsal_wrist;
  if(!side)return '';
  if(!el('pose').checked)return ' · Enable pose estimation to measure the '+side+' wrist.';
  const wrist=timing.wrist_measurable?side+' wrist measurable':side+' wrist measurement unavailable';
  const bound=availabilityBound(timing);
  const delay=bound===null || bound<0?'Sampling-to-estimate delay unknown':
    'Sampling-to-estimate upper bound '+(bound/1000).toFixed(2)+' s'+(bound>1500?' (over 1.5 s)':' (within 1.5 s)');
  return ' · '+wrist+' · '+delay+'.';
}
function updatePairReceiptAge(){
  clearTimeout(pairAgeTimer);
  const label=el('pair-receipt-age');
  if(!label)return;
  const now=performance.now();
  const delayed=[],pending=[];
  for(const [i,receipt] of lastCameraReceipt.entries()){
    if(receipt===null)continue;
    const remaining=receipt+1500-now;
    if(remaining<=0)delayed.push(i+1);
    else pending.push(remaining);
  }
  label.textContent=delayed.length?'No new snapshot received by the laptop for at least 1.5 s from '+
    (delayed.length===2?'either camera':'camera '+delayed[0])+'.':'';
  label.hidden=!delayed.length;
  if(pending.length)pairAgeTimer=setTimeout(updatePairReceiptAge,Math.ceil(Math.min(...pending)));
}
function updateLatestPair(){
  const label=el('latest-wrist-pair');
  if(!label)return;
  const streams=timingLog.observations;
  const [a,b]=streams.map(rows=>rows.at(-1));
  if(!a || !b)return;
  const prefix='Latest snapshots · camera 1 frame '+a.frame+' and camera 2 frame '+b.frame+' · ';
  const nearby=streams.map((rows,i)=>rows.filter(row=>Number.isFinite(row.draw_ms) &&
    Math.abs(row.draw_ms-(i===0?b.draw_ms:a.draw_ms))<=250));
  if(!pairCameraSamples(...nearby).some(([left,right])=>left===a && right===b)){
    label.textContent=prefix+'no unique timing match within 250 ms including clock uncertainty.';
    return;
  }
  const flags=[a.wrist_measurable,b.wrist_measurable];
  const source=flags.every(Boolean)?'both cameras':flags[0]?'camera 1 only':flags[1]?'camera 2 only':'neither camera';
  label.textContent=prefix+(flags.every(v=>typeof v==='boolean')?
    timingLog.rehearsal_wrist+' wrist measurable in '+source+'.':'wrist analysis incomplete.');
}
async function watch(slot,canvas,label,generation,inspect,progress) {
  let timed=0,fresh=0,analyzed=0,measured=0;
  let seq=0, clock;
  while(generation===run) {
    const pollStart=performance.now();
    try {
      if(!clock || performance.now()-clock.at>30000){
        clock=await calibrate(base+'/'+room.id+'/'+slot,room.cameras[slot-1]);
        if(generation!==run)return;
      }
      const r=await api(base+'/'+room.id+'/'+slot+'?after='+seq+'&pose='+el('pose').checked+'&search_second='+el('search-second').checked,room.viewer);
      if(generation!==run) return;
      if(r.status===200) {
        const blob=await r.blob();
        const retrievedAt=performance.now();
        const bitmap=await createImageBitmap(blob);
        if(generation!==run){bitmap.close();return;}
        canvas.width=bitmap.width; canvas.height=bitmap.height;
        canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
        seq=Number(r.headers.get('X-Sequence'));
        const pose=el('pose').checked && JSON.parse(r.headers.get('X-Pose') || 'null');
        const sourceTag=r.headers.get('X-Camera-Source');
        let sampled='';
        if(r.headers.has('X-Draw-Room-Ms')){
          const ms=Number(r.headers.get('X-Draw-Room-Ms')), error=Number(r.headers.get('X-Clock-Error-Ms'));
          const buffer=recent[slot-1];
          buffer.push({ms,error,seq,blob,pose,source:sourceTag,size:[canvas.width,canvas.height]});if(buffer.length>12)buffer.shift();
          sampled=' · sampled '+(ms/1000).toFixed(3)+' s (clock ±'+Math.ceil(error)+' ms)';
          el('pair').disabled=recent.some(list=>!list.length);
        }
        const match=inspect(seq,blob,pose,r.headers.has('X-Draw-Room-Ms')?Number(r.headers.get('X-Draw-Room-Ms')):
          performance.now()+clock.offset,sourceTag);
        const timing={frame:seq,camera_source:sourceTag,draw_ms:r.headers.has('X-Draw-Room-Ms')?Number(r.headers.get('X-Draw-Room-Ms')):null,
          clock_error_ms:r.headers.has('X-Clock-Error-Ms')?Number(r.headers.get('X-Clock-Error-Ms')):null,
          available_ms:r.headers.has('X-Observation-Available-Ms')?Number(r.headers.get('X-Observation-Available-Ms')):null};
        if(pose?.producer){
          const producer={model:pose.model,...pose.producer};
          let index=timingLog.pose_producers.findIndex(p=>p.model===producer.model &&
            p.code_sha256===producer.code_sha256 && p.model_sha256===producer.model_sha256 &&
            p.mediapipe_version===producer.mediapipe_version);
          if(index===-1)index=timingLog.pose_producers.push(producer)-1;
          timing.pose_producer=index;
          timing.crop_search=pose.crop_search;
        }
        if(timingLog.rehearsal_wrist){
          timing.wrist_measurable=rehearsalWristMeasurable(pose,match,canvas.width,canvas.height);
          if(timing.wrist_measurable!==null)analyzed++;
          if(timing.wrist_measurable)measured++;
        }
        timingLog.observations[slot-1].push(timing);
        lastCameraReceipt[slot-1]=retrievedAt;
        updateLatestPair();
        updatePairReceiptAge();
        if(progress){
          const bound=availabilityBound(timing);
          if(bound!==null){
            timed++;
            if(bound>=0 && bound<=1500)fresh++;
          }
          progress.textContent='Through frame '+seq+' · '+timed+' timed (minimum 30) · '+
            fresh+' of '+seq+' within 1.5 s (target 95%). '+timingLog.rehearsal_wrist+' wrist measurable in '+measured+' of '+analyzed+' analyzed snapshots.';
        }
        const sampledAt=timing.draw_ms===null ? null : timing.draw_ms-clock.offset;
        collectInterval(slot,seq,blob,pose,retrievedAt,canvas.width,canvas.height,
          sampledAt,clock.error+(timing.clock_error_ms??0),match,timing);
        let observation='';
        if(el('pose').checked) {
          observation=' · Pose estimator unavailable';
          if(pose && !pose.error) {
            const window=windows[slot-1];
            window.push({seq,blob,drawMs:timing.draw_ms});if(window.length>24) window.shift();
            drawArmPoints(canvas,pose.points);
            observation=pose.detected?' · '+Object.keys(pose.points).length+' visible arm landmarks':' · No pose detected';
            if(pose.detected_up_to_two===2)observation=' · Multiple poses detected · wrist attribution uncertain';
            if(pose.center_from_crop)observation+=' · pose found in center crop';
            if(pose.side_crop_regions)observation+=' · found in '+pose.side_crop_regions.join(' and ')+' crop';
            if(pose.second_from_crop)observation+=' · second dancer found in cropped view';
            observation+=' · Inference '+pose.inference_ms+' ms';
          }
        }
        clearTimeout(staleTimers.get(slot));
        staleTimers.set(slot,setTimeout(()=>{
          if(generation===run)label.textContent='Camera '+slot+' · no new snapshot for 1.5 s or more. Showing last frame '+seq+'.';
        },1500));
        label.textContent='Frame '+seq+' · received by server '+r.headers.get('X-Receipt-Age-Ms')+' ms before response'+sampled+observation+
          rehearsalFrameStatus(timing);
      }
    } catch(error) {
      if(generation!==run)return;
      clearTimeout(staleTimers.get(slot));
      if(!error.retryRoomRequest){label.textContent=error.message;return;}
      label.textContent='Connection interrupted. Retrying camera '+slot+'…';
      clock=null;
      await sleep(1000);
    }
    await sleep(Math.max(0,150-(performance.now()-pollStart)));
  }
}
function phoneCode(url,slot){
  const details=document.createElement('details'), label=document.createElement('summary');
  label.textContent='Scan to connect camera '+slot;
  details.append(label);
  details.ontoggle=async()=>{
    if(!details.open || details.childElementCount>1)return;
    const ns='http://www.w3.org/2000/svg';
    const image=document.createElementNS(ns,'svg');
    image.setAttribute('role','img');
    image.setAttribute('aria-label','Phone link for camera '+slot);
    details.append(image);
    try{
      const {qrcode}=await import('./vendor/qrcode-generator-2.0.4.js');
      const code=qrcode(0,'M');
      code.addData(url.href);
      code.make();
      const modules=code.getModuleCount(), size=modules+8;
      image.setAttribute('viewBox','-4 -4 '+size+' '+size);
      image.setAttribute('width',size*5);
      image.setAttribute('height',size*5);
      const background=document.createElementNS(ns,'rect');
      for(const [key,value] of Object.entries({x:-4,y:-4,width:size,height:size,fill:'white'}))background.setAttribute(key,value);
      const ink=document.createElementNS(ns,'path'), squares=[];
      for(let y=0;y<modules;y++)for(let x=0;x<modules;x++){
        if(code.isDark(y,x))squares.push('M'+x+' '+y+'h1v1h-1z');
      }
      ink.setAttribute('d',squares.join(''));
      ink.setAttribute('fill','black');
      image.append(background,ink);
    }catch{
      image.replaceWith(document.createTextNode('Use the phone link above to connect.'));
    }
  };
  return details;
}
el('create').onclick=async()=>{
  el('create').disabled=true;
  try {
    room=await (await api(base,null,{method:'POST'})).json();
    el('review-timing').hidden=true;el('discard-timing').hidden=true;el('retain-timing-label').hidden=false;el('retain-timing').checked=false;
    el('include-transcript').checked=false;timingLog=newTimingLog();timingLog.room_id=room.id;el('download-timing').hidden=false;
    el('close').hidden=false;el('discussion').hidden=false;
    expiryTimer=setTimeout(()=>releaseRoom('Room expired.'),30*60*1000);
    status.textContent='';
    const generation=++run;
    const onePhone=timingLog.planned_camera_count===1;
    el('stereo-tools').hidden=onePhone;
    const subject=el('subject');
    subject.options[1].disabled=onePhone;
    if(onePhone)subject.value='1';
    room.cameras.slice(0,onePhone?1:2).forEach((key,i)=>{
      const slot=i+1, block=document.createElement('section'), a=document.createElement('a');
      const url=new URL(location.pathname,location.origin);
      url.hash=new URLSearchParams({room:room.id,slot,key,protocol:rehearsalProtocol});
      a.href=url; a.textContent='Camera '+slot+' phone link';
      const copy=document.createElement('button');copy.textContent='Copy link';
      copy.onclick=async()=>{try{await navigator.clipboard.writeText(a.href);status.textContent='Camera '+slot+' link copied.';}catch{status.textContent='Use the phone link’s copy option.';}};
      const canvas=document.createElement('canvas'), label=document.createElement('p');
      label.textContent='Waiting for camera '+slot+(slot<=timingLog.planned_camera_count?' · planned for this rehearsal':'');
      block.append(a,document.createTextNode(' '),copy,phoneCode(url,slot),canvas,label);el('views').append(block);
      const progress=slot<=timingLog.planned_camera_count?document.createElement('p'):null;
      if(progress){
        progress.textContent='Waiting for timed observations from camera '+slot+'.';
        block.append(progress);
      }
      const askPose=async body=>(await api(base+'/'+room.id+'/'+slot+'/selected-pose-chat',room.viewer,{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
      watch(slot,canvas,label,generation,poseInspector(block,slot,askPose,canvas,origin=>setTrackedPose(slot,origin)),progress);
    });
    if(timingLog.planned_camera_count===2 && timingLog.rehearsal_wrist){
      const label=document.createElement('p');
      label.id='latest-wrist-pair';
      label.textContent='Waiting for a snapshot from each planned camera.';
      const age=document.createElement('p');
      age.id='pair-receipt-age';age.hidden=true;
      el('views').append(label,age);
    }
  } catch(error){status.textContent=error.message;el('create').disabled=false;}
};
function releaseRoom(message, countsAtClose=null) {
  for(const timer of staleTimers.values())clearTimeout(timer);
  staleTimers.clear();
  clearTimeout(pairAgeTimer);lastCameraReceipt.fill(null);
  const retain=el('retain-timing').checked;
  if(retain){
    timingLog.ended_at=new Date().toISOString();
    if(countsAtClose){
      timingLog.counts_at_close=countsAtClose;
      timingLog.export_scope='Camera freshness includes every frame accepted before the room closed.';
    }else timingLog.export_scope='Laptop observations retained after room end. Final server sequence counts unavailable.';
  }else timingLog=null;
  el('retain-timing-label').hidden=true;el('download-timing').hidden=!retain;el('review-timing').hidden=!retain;el('discard-timing').hidden=!retain;
  ++run;clearTimeout(expiryTimer);clearDiscussion();el('views').replaceChildren();el('pair').disabled=true;el('paired').replaceChildren();room=null;
  el('close').hidden=true;el('create').disabled=false;status.textContent=message+
    (retain?' Timing is available until you discard it, start another room or leave this tab.':'');
}
el('discard-timing').onclick=()=>{
  timingLog=null;el('download-timing').hidden=true;el('review-timing').hidden=true;el('discard-timing').hidden=true;
  status.textContent='Saved timing discarded.';
};
el('close').onclick=async()=>{
  const closing=room;
  if(!closing)return;
  el('close').disabled=true;
  try {
    const retain=el('retain-timing').checked;
    const url=base+'/'+closing.id+(retain?'?return_counts=true':'');
    const response=await fetch(url,{method:'DELETE',headers:{Authorization:'Bearer '+closing.viewer}});
    if(!response.ok && response.status!==404)throw Error('Could not close room.');
    let counts=null;
    if(retain && response.status===200){
      const values=await response.json().catch(()=>null);
      if(Array.isArray(values) && values.length===2 && values.every(n=>Number.isSafeInteger(n) && n>=0))counts=values;
    }
    if(room===closing)releaseRoom('Room closed.',counts);
  } catch(error){if(room===closing)status.textContent=error.message;}
  finally{el('close').disabled=false;}
};
const referenceSteps=['original start','original end','retry start','retry end'];
const referenceMarks=[];
const referenceRevisions=[];
const cameraSources=new Map(),sourceTags=new Map(),sourceAngles=new Map();
function cameraSource(){
  const track=stream?.getVideoTracks()[0];
  const id=track?.getSettings().deviceId || (track && 'track:'+track.id);
  if(!id)return null;
  if(!cameraSources.has(id))cameraSources.set(id,cameraSources.size+1);
  return cameraSources.get(id);
}
function captureSourceTag(source){
  if(!source)return null;
  const angle=screen.orientation?.angle ?? window.orientation;
  const rotated=Number.isFinite(angle) && sourceAngles.has(source) && sourceAngles.get(source)!==angle;
  const changed=rotated || !sourceTags.has(source);
  if(changed){
    sourceTags.set(source,crypto.randomUUID().replaceAll('-',''));
  }
  if(Number.isFinite(angle))sourceAngles.set(source,angle);
  if(changed)saveReferenceDraft();
  return sourceTags.get(source);
}
const referencePhrases={original:{},retry:{}};
let senderClock, senderRequest, lastPreviewSample, lastPreviewView, previewExpiry;
function canMarkPreview(){
  return senderClock && document.visibilityState==='visible' &&
    performance.now()-lastPreviewSample < 1500 && !document.querySelector('video').paused;
}
function referenceControls(){
  const step=referenceMarks.length,done=step===4;
  const name=step<2?'original':'retry';
  const phrase=referencePhrases[name];
  el('mark-reference').disabled=!canMarkPreview() || done;
  el('retap-reference').disabled=!canMarkPreview() || !step || (step===2 && !!referencePhrases.retry.cue_mark);
  el('retap-reference').textContent=step?'Replace '+referenceMarks.at(-1).boundary+' with this tap':'Replace last boundary with this tap';
  el('reference-dancer').disabled=done || step%2===1;
  el('reference-cue').disabled=done || step%2===1 || !!phrase.cue_mark;
  for(const id of ['tap-error','tap-basis'])el(id).disabled=done || !!phrase.cue_mark;
  el('mark-cue').disabled=!canMarkPreview() || done || !!phrase.cue_mark;
  el('mark-cue').textContent=phrase.cue_mark ? name+' cue marked' : 'Mark '+name+' cue';
}
const draftKey='dancecoach.reference.'+params.get('room')+'.'+params.get('slot');
const draftFields=['reference-dancer','reference-cue','tap-error','tap-basis'];
function saveReferenceDraft(){
  if(!sender || !el('retain-reference').checked)return;
  try{
    sessionStorage.setItem(draftKey,JSON.stringify({
      marks:referenceMarks,boundary_revisions:referenceRevisions,phrases:referencePhrases,cameras:[...cameraSources],tags:[...sourceTags],angles:[...sourceAngles],
      fields:draftFields.map(id=>el(id).value)
    }));
  }catch{
    el('reference-status').textContent='The browser could not save these marks for reload. Keep this page open.';
  }
}
el('retain-reference').onchange=()=>{
  if(el('retain-reference').checked)saveReferenceDraft();
  else sessionStorage.removeItem(draftKey);
};
for(const id of draftFields)el(id).addEventListener('input',saveReferenceDraft);
if(sender){
  try{
    const draft=JSON.parse(sessionStorage.getItem(draftKey));
    if(draft){
      referenceMarks.push(...draft.marks);
      referenceRevisions.push(...(draft.boundary_revisions??[]));
      Object.assign(referencePhrases,draft.phrases);
      for(const [key,value] of draft.cameras)cameraSources.set(key,value);
      for(const [key,value] of draft.tags)sourceTags.set(key,value);
      for(const [key,value] of draft.angles ?? [])sourceAngles.set(key,value);
      draftFields.forEach((id,i)=>{el(id).value=draft.fields[i];});
      el('retain-reference').checked=true;
      el('save-reference').disabled=referenceMarks.length!==4;
      el('mark-reference').textContent=referenceMarks.length===4?'Both intervals marked':'Mark '+referenceSteps[referenceMarks.length];
      el('reference-status').textContent='Restored reviewer marks from this tab.';
      referenceControls();
    }
  }catch{el('reference-status').textContent='The saved reviewer draft could not be restored.';}
}
el('mark-cue').onclick=()=>{
  if(!canMarkPreview() || referenceMarks.length>=4)return;
  const name=referenceMarks.length<2?'original':'retry';
  const phrase=referencePhrases[name];
  if(phrase.cue_mark)return;
  const stamp=performance.now()+senderClock.offset;
  const input=el('tap-error'),basis=el('tap-basis').value.trim();
  if(!input.validity.valid || (input.value!=='' && !basis) || (basis && input.value==='')){
    el('reference-status').textContent='Enter a nonnegative tap error and its basis, or leave both blank.';
    return;
  }
  phrase.cue_mark={camera_view:lastPreviewView,sample_age_at_tap_ms:Math.round(performance.now()-lastPreviewSample),room_ms:stamp,clock_error_ms:senderClock.error};
  if(input.value!=='')Object.assign(phrase.cue_mark,{tap_error_ms:input.valueAsNumber,tap_error_basis:basis});
  phrase.cue=el('reference-cue').value.trim() || null;
  saveReferenceDraft();
  referenceControls();
};
function boundaryMark(boundary,roomMs){
  return {sample_age_at_tap_ms:Math.round(performance.now()-lastPreviewSample),boundary,room_ms:roomMs,
    clock_error_ms:senderClock.error,camera_source:cameraSource(),camera_view:lastPreviewView};
}
el('retap-reference').onclick=()=>{
  const old=referenceMarks.at(-1);
  if(!canMarkPreview() || !old || (referenceMarks.length===2 && referencePhrases.retry.cue_mark))return;
  const roomMs=performance.now()+senderClock.offset;
  if(roomMs<=old.room_ms)return;
  const replacement=boundaryMark(old.boundary,roomMs);
  referenceRevisions.push({previous:old,replacement});
  referenceMarks[referenceMarks.length-1]=replacement;
  el('reference-status').textContent='Updated '+old.boundary+'. The export keeps both taps.';
  saveReferenceDraft();
  referenceControls();
};
el('mark-reference').onclick=()=>{
  if(!canMarkPreview() || referenceMarks.length===referenceSteps.length)return;
  const roomMs=performance.now()+senderClock.offset;
  if(referenceMarks.length && roomMs<=referenceMarks.at(-1).room_ms)return;
  const step=referenceMarks.length;
  const phrase=referencePhrases[step<2?'original':'retry'];
  if(step%2===0){
    phrase.dancer=el('reference-dancer').value.trim() || null;
    phrase.cue=el('reference-cue').value.trim() || null;
  }
  referenceMarks.push(boundaryMark(referenceSteps[step],roomMs));
  el('reference-status').textContent='Marked '+referenceMarks.at(-1).boundary+'.';
  if(referenceMarks.length===referenceSteps.length){
    el('mark-reference').disabled=true;el('save-reference').disabled=false;
    el('mark-reference').textContent='Both intervals marked';
  }else el('mark-reference').textContent='Mark '+referenceSteps[referenceMarks.length];
  if(referenceMarks.length===2){
    for(const id of ['reference-dancer','reference-cue','tap-error','tap-basis'])el(id).value='';
  }
  saveReferenceDraft();
  referenceControls();
};
el('save-reference').onclick=()=>{
  const record={protocol:params.get('protocol')??'rehearsal-v1',room_id:params.get('room'),camera:Number(params.get('slot')),
    basis:'Reviewer tap on phone preview mapped to room time; display and reaction uncertainty supplied per cue when available',marks:referenceMarks,boundary_revisions:referenceRevisions,phrases:referencePhrases};
  const url=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='dancecoach-reference-times.json';
  link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
async function showActiveCamera(track,generation){
  const settings=track.getSettings();
  const facing={environment:'rear-facing',user:'front-facing',left:'left-facing',right:'right-facing'};
  const lens=[track.label,facing[settings.facingMode]].filter(Boolean).join(' · ');
  el('active-lens').textContent=(lens?'Active camera · '+lens:'Active camera · lens identity unavailable')+
    '. Stop sharing to choose another camera.';
  let devices;
  try{devices=await navigator.mediaDevices.enumerateDevices();}catch{return;}
  if(generation!==run)return;
  const picker=el('device-camera');
  const cameras=devices.filter(d=>d.kind==='videoinput' && d.deviceId);
  for(const old of picker.querySelectorAll('[data-device]'))old.remove();
  cameras.forEach((device,i)=>{
    const option=new Option(device.label || 'Device camera '+(i+1),'device:'+device.deviceId);
    option.dataset.device='';picker.add(option);
    if(device.deviceId===settings.deviceId)picker.value=option.value;
  });
}
let screenLock = null;
let lockRequest = 0;
async function keepSenderAwake(){
  if(!sender || !stream || document.visibilityState!=='visible' || screenLock)return;
  const request=++lockRequest;
  const hint=el('screen-status');
  hint.textContent='Keep this phone unlocked with the camera page visible.';
  if(!navigator.wakeLock)return;
  try{
    const lock=await navigator.wakeLock.request('screen');
    if(request!==lockRequest || !stream || document.visibilityState!=='visible'){
      await lock.release();return;
    }
    screenLock=lock;
    hint.textContent='Keeping the screen awake while sharing. Leave this camera page visible.';
    lock.addEventListener('release',()=>{
      if(screenLock!==lock)return;
      screenLock=null;
      hint.textContent='Screen can sleep. Keep this phone unlocked with the camera page visible.';
    });
  }catch{/* Camera sharing works when the browser declines a screen lock. */}
}
document.addEventListener('visibilitychange',()=>{
  if(!sender)return;
  if(document.visibilityState==='visible')void keepSenderAwake();
  else senderClock=null;
  referenceControls();
});
function stop() {
  ++lockRequest;
  const lock=screenLock;
  screenLock=null;
  if(lock)void lock.release().catch(()=>{});
  el('screen-status').textContent='';
  clearTimeout(previewExpiry);
  senderRequest?.abort();senderClock=null;referenceControls();
  ++run;stream?.getTracks().forEach(t=>t.stop());stream=null;
  document.querySelector('video').srcObject=null;el('device-camera').disabled=false;el('active-lens').textContent='';el('start').disabled=false;el('stop').disabled=true;
}
// Wait for the preview to present another camera frame before stamping a draw.
function nextPresentedFrame(video,signal){
  return new Promise(resolve=>{
    let callback;
    function finish(stamp){
      clearTimeout(timer);
      if(callback!==undefined)video.cancelVideoFrameCallback(callback);
      signal.removeEventListener('abort',abort);
      resolve(stamp);
    }
    const abort=()=>finish(null);
    const timer=setTimeout(abort,1500);
    signal.addEventListener('abort',abort,{once:true});
    if(signal.aborted){abort();return;}
    callback=video.requestVideoFrameCallback((_,metadata)=>finish(metadata.presentedFrames));
  });
}
el('stop').onclick=()=>{stop();status.textContent='Sharing stopped.';};
window.addEventListener('pagehide',()=>{if(sender) stop();});
el('start').onclick=async()=>{
  el('start').disabled=true;el('device-camera').disabled=true;el('stop').disabled=false;
  const generation=++run;
  try {
    const choice=el('device-camera').value;
    const constraints=choice.startsWith('device:')?{deviceId:{exact:choice.slice(7)}}:{facingMode:{ideal:choice}};
    let media;
    try {
      media=await navigator.mediaDevices.getUserMedia({video:constraints,audio:false});
    } catch (error) {
      const guidance={
        NotAllowedError:'Camera access is blocked. Allow camera access for this site in your browser settings, then tap Start sharing.',
        NotReadableError:'The camera could not start. Close other apps using it or choose another camera, then tap Start sharing.',
        NotFoundError:'No camera was found. Connect a camera or open this camera link on your phone.',
        OverconstrainedError:'This camera is unavailable. Choose a camera preference, then tap Start sharing.'
      };
      throw Error(guidance[error.name] || error.message);
    }
    if(generation!==run){media.getTracks().forEach(t=>t.stop());return;}
    stream=media;
    senderRequest=new AbortController();
    const {signal}=senderRequest;
    const track=media.getVideoTracks()[0];
    track.addEventListener('ended',()=>{
      if(generation!==run)return;
      stop();
      status.textContent='Camera ended. Tap Start sharing to reconnect to this room.';
    },{once:true});
    const video=document.querySelector('video');video.srcObject=stream;await video.play();
    if(generation!==run)return;
    void keepSenderAwake();
    void showActiveCamera(media.getVideoTracks()[0],generation);
    const source=cameraSource();
    el('stop').disabled=false;
    const canvas=document.createElement('canvas');
    const path=base+'/'+encodeURIComponent(params.get('room'))+'/'+encodeURIComponent(params.get('slot'));
    let clock,lastFrame;
    while(generation===run) {
      try {
        if(!clock || performance.now()-clock.at>30000)clock=await calibrate(path,params.get('key'),signal);
        if(generation!==run)return;
        if(track.readyState==='ended')throw Error('Camera ended. Start sharing to reconnect.');
        const stamp=video.requestVideoFrameCallback ? await nextPresentedFrame(video,signal) :
          (video.getVideoPlaybackQuality?.().totalVideoFrames || video.currentTime);
        if(generation!==run)return;
        if(track.muted || video.paused || video.readyState<2 || stamp==null || stamp===lastFrame){
          senderClock=null;referenceControls();
          status.textContent='Waiting for a new camera frame.';
          await sleep(200);
          continue;
        }
        lastFrame=stamp;
        lastPreviewSample=performance.now();
        senderClock=document.visibilityState==='visible' ? clock : null;
        referenceControls();
        clearTimeout(previewExpiry);
        previewExpiry=setTimeout(()=>{senderClock=null;referenceControls();},1500);
        const scale=Math.min(1,480/Math.max(video.videoWidth,video.videoHeight));
        canvas.width=Math.max(1,Math.round(video.videoWidth*scale));
        canvas.height=Math.max(1,Math.round(video.videoHeight*scale));
        const sourceTag=captureSourceTag(source);
        lastPreviewView=sourceTag;
        const startDraw=performance.now();
        canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
        const endDraw=performance.now();
        const draw=(startDraw+endDraw)/2+clock.offset;
        const error=clock.error+(endDraw-startDraw)/2+1;
        const body=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.75));
        if(generation!==run)return;
        const headers=error<=5000 ? {'X-Draw-Room-Ms':draw.toFixed(2),'X-Clock-Error-Ms':Math.ceil(error)} : {};
        if(sourceTag)headers['X-Camera-Source']=sourceTag;
        await api(path,params.get('key'),{method:'PUT',body,signal,headers});
        if(generation===run)status.textContent='Sharing camera '+params.get('slot')+'.';
        await sleep(Math.max(0,200-(performance.now()-startDraw)));
      } catch(error) {
        if(generation!==run)return;
        if(!error.retryRoomRequest)throw error;
        senderClock=clock=null;
        referenceControls();
        status.textContent='Connection interrupted. Retrying camera sharing…';
        await sleep(1000);
      }
    }
  } catch(error){if(generation===run){stop();status.textContent=error.message;}}
};

let evidencePlayback=0;
function showConversation(){
  ++evidencePlayback;
  const slot=Number(el('subject').value);
  el('answers').replaceChildren();el('evidence').hidden=true;
  for(const turn of conversations[slot-1]){
    const article=document.createElement('article'), prompt=document.createElement('strong'), text=document.createElement('p');
    prompt.textContent=turn.question;text.textContent=turn.answer;article.append(prompt,text);
    for(const {event,blob} of turn.citations){
      const link=document.createElement('button');
      link.textContent='Camera '+slot+' · frame '+event.frame+' · '+event.received_s.toFixed(2)+' s';
      link.onclick=async()=>{
        const token=++evidencePlayback;
        const bitmap=await createImageBitmap(blob);
        if(!link.isConnected || token!==evidencePlayback){bitmap.close();return;}
        const figure=el('evidence'), canvas=figure.querySelector('canvas');
        canvas.width=bitmap.width;canvas.height=bitmap.height;
        canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
        figure.querySelector('figcaption').textContent=link.textContent+' · original snapshot';
        figure.hidden=false;
      };
      article.append(link);
      const age=document.createElement('p');
      if(Number.isFinite(event.draw_room_ms) && Number.isFinite(event.clock_error_ms) &&
         Number.isFinite(turn.questionMs) && Number.isFinite(turn.answerMs)){
        const seconds=ms=>(ms/1000).toFixed(2)+' s';
        age.textContent='Frame '+event.frame+' age since phone sampling · at question '+
          seconds(turn.questionMs-event.draw_room_ms)+' · at answer '+seconds(turn.answerMs-event.draw_room_ms)+
          ' · clock uncertainty ±'+Math.ceil(event.clock_error_ms)+' ms.';
      }else age.textContent='Frame '+event.frame+' · phone sampling age unknown.';
      article.append(age);
    }
    for(const rise of turn.raises??[]){
      const replay=document.createElement('button'), samples=rise.frames;
      replay.textContent='Replay '+rise.side+' raise · frames '+samples[0].seq+'–'+samples.at(-1).seq;
      const sampled=samples.every((f,i)=>Number.isFinite(f.drawMs) && (!i || f.drawMs>=samples[i-1].drawMs));
      const timeMs=f=>sampled?f.drawMs:1000*f.received_s;
      const basis=sampled?'phone sampling timing':'server receipt timing';
      replay.onclick=async()=>{
        const token=++evidencePlayback, start=performance.now();
        const figure=el('evidence'), canvas=figure.querySelector('canvas');
        for(const f of samples){
          await sleep(Math.max(0,start+timeMs(f)-timeMs(samples[0])-performance.now()));
          if(token!==evidencePlayback || !replay.isConnected)return;
          const bitmap=await createImageBitmap(f.blob);
          if(token!==evidencePlayback || !replay.isConnected){bitmap.close();return;}
          canvas.width=bitmap.width;canvas.height=bitmap.height;
          canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
          figure.querySelector('figcaption').textContent=replay.textContent+' · frame '+f.seq+' · '+basis;
          figure.hidden=false;
        }
      };
      article.append(replay);
    }
    for(const gap of turn.timeBreaks??[]){
      const note=document.createElement('p');
      note.textContent=gap.source_changed?'Raise counting restarted at frame '+gap.current+' because camera source continuity was lost.':
        'Raise counting restarted at frame '+gap.current+' · '+gap.basis+
        ' interval from frame '+gap.previous+' was '+(gap.elapsed_ms/1000).toFixed(2)+' s'+
        (gap.basis==='phone sampling'?' (clock uncertainty ±'+gap.clock_bound_ms+' ms)':'')+'.';
      article.append(note);
    }
    const timing=document.createElement('p');
    timing.textContent='Newest frame received '+turn.age+' ms before question · Reply took '+turn.delay+' s';
    article.append(timing);el('answers').append(article);
  }
}
el('subject').onchange=()=>{el('change').value=requests[Number(el('subject').value)-1]?.change || '';renderRequest();el('chat-status').textContent='';showConversation();};
el('chat').onsubmit=async e=>{
  e.preventDefault();
  const slot=Number(el('subject').value), frames=new Map(windows[slot-1].map(o=>[o.seq,o.blob]));
  const drawTimes=new Map(windows[slot-1].map(o=>[o.seq,o.drawMs]));
  const recentFrames=[...frames.keys()];
  const saved=requests[slot-1];
  if(saved)frames.set(saved.frame.seq,saved.frame.blob);
  const retry=saved?.comparison?.images[1];
  if(retry)frames.set(retry.seq,retry.blob);
  const field=el('chat').querySelector('textarea'), question=field.value.trim();
  if(!frames.size){el('chat-status').textContent='Waiting for an analyzed frame from this camera.';return;}
  if(!question)return;
  const button=el('chat').querySelector('button'), turns=conversations[slot-1];
  const citedFrames=new Set(),priorRaises=new Map();
  for(const turn of turns){
    for(const {event,blob} of turn.citations){
      citedFrames.delete(event.frame);
      citedFrames.add(event.frame);
      frames.set(event.frame,blob);
    }
    for(const rise of turn.raises??[])priorRaises.set(rise.side+rise.peak_id,rise);
  }
  const history=turns.map(({question,answer,citations})=>({question,answer:
    (citations.length?'Cited frames '+citations.map(c=>c.event.frame).join(', ')+'. ':'')+answer}));
  const start=performance.now(), generation=run;
  questionRequest=new AbortController();button.disabled=true;el('chat-status').textContent='Reading frame estimates…';
  try{
    const response=await api(base+'/'+room.id+'/'+slot+'/chat',room.viewer,{method:'POST',signal:questionRequest.signal,
      headers:{'Content-Type':'application/json'},body:JSON.stringify({frames:recentFrames,cited_frames:[...citedFrames].slice(-104),revision:saved?.revision,retry_frame:retry?.seq,question,history})});
    const result=await response.json();
    if(generation!==run)return;
    const citedIds=new Set(result.events.map(e=>e.id));
    const raises=new Map([...priorRaises].filter(([,r])=>citedIds.has(r.peak_id)));
    for(const r of result.raise_replays??[]){
      raises.set(r.side+r.peak_id,{side:r.side,peak_id:r.peak_id,frames:r.frames.map(f=>({...f,blob:frames.get(f.seq),drawMs:drawTimes.get(f.seq)}))});
    }
    turns.push({question,answer:result.answer,age:result.receipt_age_at_question_ms,questionMs:result.question_room_ms,answerMs:result.answer_room_ms,delay:((performance.now()-start)/1000).toFixed(2),
      timeBreaks:result.camera_time_breaks,raises:[...raises.values()],
      citations:result.events.map(event=>({event,blob:frames.get(event.frame)}))});
    if(turns.length>4)turns.shift();
    field.value='';el('chat-status').textContent='';showConversation();
  } catch(error){if(generation===run)el('chat-status').textContent=error.message;}
  finally{if(generation===run)button.disabled=false;}
};

function measureArms(cal,pairFor){
  const arms={};
  for(const side of ['left','right']){
    const {wrist:point,ratio,missing}=measureStereoArm(cal,side,pairFor);
    arms[side]={point,missing,depth_cm:point?Number((point.xyz[2]/10).toFixed(1)):null,
      reach_percent:ratio===null?null:Number((ratio*100).toFixed(1))};
  }
  return arms;
}

function reachSummary(arms){
  const readings=Object.entries(arms).map(([side,arm])=>side+' '+(arm.reach_percent===null?'unavailable ('+arm.missing.join(', ')+')':arm.reach_percent+'%'));
  return ' Estimated shoulder-to-wrist reach as a percentage of this dancer’s upper arm plus forearm · '+readings.join(' · ')+'.';
}

function stereoDiscussion(roomId,arms,samples,figures,{selection=null,floor=null,saved=null,inspector=null}={}){
  const panel=document.createElement('section'),form=document.createElement('form'),label=document.createElement('label');
  const input=document.createElement('input'),ask=document.createElement('button'),history=[];
  label.textContent='Question about this stereo estimate ';input.required=true;input.maxLength=500;
  ask.textContent='Ask coach';label.append(input);form.append(label,ask);panel.append(form);
  const frames=samples.map(s=>({frame:s.seq,draw_ms:s.ms,error_ms:s.error}));
  const body={frames,selection};
  const earlier=document.createElement('select'),choices=[];
  const comparisons=new Map();
  const correct=document.createElement('button');
  correct.type='button';correct.textContent='Correct identity · different dancers';
  correct.hidden=true;
  correct.onclick=()=>{
    const id=choices[Number(earlier.value)-1],prior=reviewedWrists.get(id);
    if(!prior || ask.disabled)return;
    const correction={earlier_measurement_id:id,earlier_frames:prior.saved.frames.slice(),
      earlier_wrist:{frames:prior.frames,selection:prior.selection},corrected_at:new Date().toISOString(),source:'reviewer',association:'different dancers',
      superseded_answers:comparisons.get(id)?.map(row=>row.turn)??[]};
    (saved.identity_corrections??=[]).push(correction);
    for(const row of comparisons.get(id)??[]){
      row.answer.prepend('Superseded after dancer identity correction. ');
      if(row.grid)row.grid.prepend('Superseded comparison. ');
    }
    earlier.selectedOptions[0].disabled=true;
    earlier.selectedIndex=0;history.length=0;correct.hidden=true;
    const note=document.createElement('p');
    note.textContent='Identity corrected. Earlier camera frames '+prior.saved.frames.join(' / ')+
      ' show a different dancer. Choose another earlier sample to compare.';
    panel.append(note);
  };
  if(selection?.floor){
    earlier.add(new Option('This sample alone',''));
    for(const [id,row] of reviewedWrists){
      if(row.floor!==floor || row.selection.side!==selection.side ||
          Math.max(...row.frames.map(f=>f.draw_ms+f.error_ms))>=Math.min(...frames.map(f=>f.draw_ms-f.error_ms)))continue;
      choices.push(id);
      earlier.add(new Option('Same dancer · earlier frame '+row.frames[0].frame,String(choices.length)));
    }
    if(choices.length){
      const pick=document.createElement('label');pick.textContent='Compare with a sample you identify as the same dancer ';
      pick.append(earlier);form.prepend(pick);form.append(correct);
      earlier.onchange=()=>{history.length=0;correct.hidden=!earlier.value;};
    }
  }
  for(const [side,{depth_cm,reach_percent,missing}] of Object.entries(arms)){
    body[side]={depth_cm,reach_percent};
    if(missing?.length)body[side].reach_diagnostics=missing;
  }
  form.onsubmit=async event=>{
    event.preventDefault();
    const question=input.value.trim();
    if(!question || ask.disabled)return;
    const overlay=inspector?.select.value;
    const landmark=overlay?.includes('_')?overlay:null;
    const prior=reviewedWrists.get(choices[Number(earlier.value)-1]);
    if(earlier.value && !prior){earlier.selectedIndex=0;history.length=0;input.setCustomValidity('Earlier measurement removed. Choose another sample.');input.reportValidity();input.setCustomValidity('');return;}
    const earlier_same_dancer=prior?{frames:prior.frames,selection:prior.selection}:null;
    const repeat=saved?.repeat??saved?.image_repeat;
    const repeat_image_comparison=repeat?{reviewer:repeat.reviewer,frames:saved.frames,
      model_offsets_px:[0,1].map(i=>repeat.model_comparisons?.[i]?.offset_px??null)}:null;
    const target=prior?.saved.requested_change;
    const wrist_goal_id=target && frames.every(f=>f.draw_ms-f.error_ms>target.saved_room_ms)?target.id:null;
    ask.disabled=true;earlier.disabled=true;correct.disabled=true;
    const answer=document.createElement('p');panel.append(answer);
    try{
      const reply=await (await api(base+'/'+roomId+'/stereo-chat',room.viewer,{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({...body,inspected_landmark:landmark,different_dancer_selections:saved?.identity_corrections?.slice(-32).map(c=>c.earlier_wrist),repeat_measurement:saved?.repeat??null,earlier_repeat:prior?.saved.repeat??null,repeat_image_comparison,earlier_same_dancer,wrist_goal_id,question,history:history.slice(-4)})})).json();
      if(!panel.isConnected)return;
      const subject=landmark?landmark.replace('_',' '):null;
      history.push({question:subject?'['+subject+'] '+question:question,answer:reply.answer});
      answer.textContent=question+' — '+reply.answer;input.value='';
      if(subject)answer.append(' (inspected '+subject+')');
      let comparison;
      if(prior){
        const id=prior.saved.measurement_id;
        if(!comparisons.has(id))comparisons.set(id,[]);
        comparison={answer,turn:{question,answer:reply.answer}};
        comparisons.get(id).push(comparison);
      }
      if(reply.wrist_goal_result){
        const result=reply.wrist_goal_result,grid=document.createElement('p');
        const range=result.sampled_directed_change_cm;
        if(saved && prior && reviewedWrists.has(choices[Number(earlier.value)-1])){
          const checks=(saved.retry_checks??=[]),previous=checks.findIndex(check=>check.goal_id===result.id);
          const check={earlier_measurement_id:prior.saved.measurement_id,goal_id:result.id,earlier_frames:prior.saved.frames.slice(),checked_room_ms:reply.timing.answer_room_ms,
            grid_verdict:result.two_pixel_grid_verdict,grid_range_cm:range??null,
            reviewed_range_cm:result.reviewed_change_range_cm??null,repeat_crosses_target:result.reviewed_readings_cross_target??null};
          if(previous===-1)checks.push(check);else checks[previous]=check;
        }
        const verdict={'all met':'All two-pixel grid placements met the target.','all short':'All two-pixel grid placements fell short.',
          mixed:'The verdict changes with tap placement.',unavailable:'Tap sensitivity is unknown.'};
        if(comparison)comparison.grid=grid;
        grid.className='tap-verdict';grid.textContent=(range?'Sampled change toward the target: '+range.join(' to ')+' cm. ':'')+
          verdict[result.two_pixel_grid_verdict];
        if(result.reviewed_change_range_cm){
          grid.textContent+=' Original and repeat readings give '+result.reviewed_change_range_cm.join(' to ')+' cm toward the target.';
        }
        panel.append(grid);
      }
      if(reply.timing){
        const timing=document.createElement('p');
        const {frames,answer_delay_ms}=reply.timing;
        const ages=frames.map(f=>'Camera '+f.camera+' frame '+f.frame+' was sampled '+
          (f.age_at_question_ms/1000).toFixed(2)+' s before the question (±'+Math.ceil(f.error_ms)+' ms)');
        timing.textContent=ages.join('. ')+'. The server took '+(answer_delay_ms/1000).toFixed(2)+' s to answer.';
        panel.append(timing);
      }
      const cited=prior?[...prior.figures,...figures]:reply.events.some(e=>e.id==='stereo-estimate')?figures:[];
      cited.forEach(figure=>{
        const cite=document.createElement('button');cite.textContent=figure.querySelector('figcaption').textContent;
        cite.onclick=()=>{
          if(inspector){inspector.select.value=overlay;inspector.select.dispatchEvent(new Event('change'));}
          const item=figure.closest('details');if(item)item.open=true;figure.tabIndex=-1;figure.focus();figure.scrollIntoView({block:'center'});};
        answer.append(' ',cite);
      });
      for(const [record,container,caption] of [[prior?.saved,prior?.figures[0], 'Inspect earlier repeat taps'],
          [saved,panel,'Inspect original and repeat taps']]){
        if(!record?.repeat && !record?.image_repeat)continue;
        const compare=document.createElement('button');compare.textContent=caption;
        compare.onclick=()=>{
          const item=container.closest('details'),result=item?.querySelector('.repeat-comparison');
          if(result){item.open=result.open=true;result.tabIndex=-1;result.focus();result.scrollIntoView({block:'center'});}
        };
        answer.append(' ',compare);
      }
    }catch(error){answer.textContent=error.message;}
    finally{ask.disabled=false;earlier.disabled=false;correct.disabled=false;}
  };
  return panel;
}

function manualWristReview(roomId,samples,figureFor){
  const section=document.createElement('section'),start=document.createElement('button'),message=document.createElement('p');
  start.textContent='Mark a wrist in both frames';
  section.append(start,message);
  start.onclick=async()=>{
    start.disabled=true;
    try{
      const fit=await roomCalibration();
      const cal=readCalibration(fit,roomId,samples.map(s=>s.size),samples.map(s=>s.source));
      const figures=await Promise.all(samples.map(figureFor));
      if(!section.isConnected)return;
      const box=document.createElement('section'),side=document.createElement('select'),label=document.createElement('label');
      for(const name of ['right','left'])side.add(new Option(name,name));
      label.append('Dancer’s wrist ',side);
      const pair=document.createElement('div');pair.className='phrase-views';pair.append(...figures);
      const confirm=document.createElement('button'),reading=document.createElement('p');
      confirm.textContent='Confirm same dancer and measure';confirm.disabled=true;
      box.className='manual-wrist';box.append(label,pair,confirm,reading);section.append(box);
      message.textContent='Tap the same anatomical wrist in each image.';
      const points=[null,null];
      const canvases=figures.map(f=>f.querySelector('canvas'));
      const originals=canvases.map(c=>c.getContext('2d').getImageData(0,0,c.width,c.height));
      const aids=[null,null],toggle=document.createElement('input'),aidLabel=document.createElement('label');
      toggle.type='checkbox';aidLabel.append(toggle,' Show wrist suggestions from the live pose model');
      box.insertBefore(aidLabel,pair);
      function suggestion(i){
        const pose=samples[i].pose,p=pose?.points?.[side.value+'_wrist'];
        if(pose?.detected_up_to_two!==1 || !Array.isArray(p) || p.length!==2 ||
            !p.every(v=>Number.isFinite(v) && v>=0 && v<=1))return null;
        return {point:p,model:pose.model,model_sha256:pose.producer?.model_sha256};
      }
      function draw(i){
        const c=canvases[i],ctx=c.getContext('2d'),candidate=toggle.checked && suggestion(i);
        ctx.putImageData(originals[i],0,0);ctx.lineWidth=2;
        if(candidate){
          const [x,y]=candidate.point.map((v,j)=>v*(j?c.height:c.width));
          ctx.strokeStyle='#d782ff';ctx.beginPath();ctx.moveTo(x-6,y);ctx.lineTo(x+6,y);
          ctx.moveTo(x,y-6);ctx.lineTo(x,y+6);ctx.stroke();
        }
        if(points[i]){
          ctx.strokeStyle='yellow';ctx.beginPath();ctx.arc(points[i][0]*c.width,points[i][1]*c.height,6,0,2*Math.PI);ctx.stroke();
        }
      }
      function redraw(){
        const available=canvases.map((_,i)=>suggestion(i)?i+1:null).filter(Boolean);
        toggle.disabled=!available.length;
        if(toggle.disabled)toggle.checked=false;
        canvases.forEach((_,i)=>draw(i));
        message.textContent=(toggle.checked?'Purple wrist suggestions in camera '+available.join(' and ')+'. ':'')+
          'Tap the same anatomical wrist in each image.';
      }
      side.onchange=()=>{points.fill(null);aids.fill(null);confirm.disabled=true;reading.textContent='';redraw();};
      toggle.onchange=redraw;redraw();
      canvases.forEach((c,i)=>{
        c.style.cursor='crosshair';
        c.onclick=e=>{
          const rect=c.getBoundingClientRect(),x=(e.clientX-rect.left)/rect.width,y=(e.clientY-rect.top)/rect.height;
          points[i]=[x,y];aids[i]=toggle.checked?suggestion(i):null;draw(i);
          confirm.disabled=!points.every(Boolean);
          reading.textContent=confirm.disabled?'Tap the wrist in the other view.':'Confirm the two selections.';
        };
      });
      confirm.onclick=()=>{
        if(boardChecks.get(fitKey(fit))?.passed===false){reading.textContent='This fit failed its board check. Recheck or refit the cameras.';return;}
        const point=reconstructPoint(cal,points);
        if(!point){reading.textContent='The two rays do not give a reliable intersection. Adjust the selections.';return;}
        side.disabled=true;toggle.disabled=true;confirm.disabled=true;start.disabled=false;message.textContent='';
        for(const c of canvases){c.onclick=null;c.style.cursor='default';}
        const arms={left:{depth_cm:null,reach_percent:null},right:{depth_cm:null,reach_percent:null}};
        const depth=Number((point.xyz[2]/10).toFixed(1));
        arms[side.value].depth_cm=depth;
        reading.textContent='Reviewer-selected '+side.value+' wrist · camera 1 optical-axis depth '+depth+
          ' cm · reprojection error '+point.error.toFixed(1)+' px · ray angle '+point.angle.toFixed(1)+'°.';
        const selection={side:side.value,points};
        if(aids.some(Boolean)){
          selection.suggestions_at_tap=aids;
          reading.textContent+=' Model suggestion visible during the tap in camera '+
            aids.flatMap((a,i)=>a?[i+1]:[]).join(' and ')+'.';
        }
        const floor=floorPlanes.get(fitKey(fit));
        if(floor && samples.every((s,i)=>s.seq>=floor.frames[i])){
          const height=(floor.offset_mm+floor.normal.reduce((sum,n,k)=>sum+n*point.xyz[k],0))/10;
          const taps=tapHeightRange(cal,points,floor);
          selection.floor={two_pixel_grid:taps,signed_height_cm:Number(height.toFixed(1)),frames:floor.frames,plane_rms_mm:floor.plane_rms_mm};
          reading.textContent+=' Signed height above reviewer-declared floor: '+height.toFixed(1)+' cm.';
          reading.textContent+=' Moving each tap coordinate by up to two pixels on a test grid gave '+
            taps.low_cm+' to '+taps.high_cm+' cm ('+taps.accepted+'/81 reconstructed).';
        }
        const saved={measurement_id:crypto.randomUUID(),side:side.value,frames:samples.map(s=>s.seq),draw_ms:samples.map(s=>s.ms),
          clock_error_ms:samples.map(s=>s.error),camera_sources:samples.map(s=>s.source),
          points,xyz_camera1_mm:point.xyz,depth_cm:depth,reprojection_px:point.error,
          suggestions_at_tap:selection.suggestions_at_tap??null,floor:selection.floor??null,method:'reviewer-selected stereo wrist'};
        const retained=(timingLog.manual_wrists??=[]);
        retained.push(saved);
        wristImages.set(saved,samples.map(s=>s.blob));
        box.append(stereoDiscussion(roomId,arms,samples,figures,{selection,floor,saved}),repeatWristReview(saved,cal,originals,floor,samples.map((_,i)=>suggestion(i))));
        confirm.onclick=null;
        const item=document.createElement('details'),title=document.createElement('summary'),discard=document.createElement('button');
        title.textContent=side.value+' wrist · camera 1 frame '+samples[0].seq+' · '+(samples[0].ms/1000).toFixed(3)+' s · '+depth+' cm';
        const id=saved.measurement_id;
        if(selection.floor){
          const frames=samples.map(s=>({frame:s.seq,draw_ms:s.ms,error_ms:s.error}));
          reviewedWrists.set(id,{figures,selection,floor,frames,saved});
          const goal=document.createElement('form'),label=document.createElement('label'),direction=document.createElement('select');
          const amount=document.createElement('input'),save=document.createElement('button'),note=document.createElement('p');
          for(const value of ['higher','lower'])direction.add(new Option(value,value));
          direction.setAttribute('aria-label','Requested direction');
          amount.type='number';amount.min='0.1';amount.step='0.1';amount.required=true;
          label.append('On the retry, place this wrist ',direction,' by at least ',amount,' cm.');
          save.textContent='Save change before retry';goal.append(label,save);box.append(goal,note);
          goal.onsubmit=async e=>{
            e.preventDefault();save.disabled=true;amount.disabled=true;direction.disabled=true;
            try{
              const request={frames,selection,direction:direction.value,minimum_cm:amount.valueAsNumber};
              const result=await (await api(base+'/'+roomId+'/wrist-goals',room.viewer,{method:'POST',
                headers:{'Content-Type':'application/json'},body:JSON.stringify(request)})).json();
              saved.requested_change=result;
              note.textContent='Requested before retry: '+result.direction+' by at least '+result.minimum_cm+' cm.';
              goal.remove();
            }catch(error){note.textContent=error.message;save.disabled=false;amount.disabled=false;direction.disabled=false;}
          };
        }
        discard.textContent='Remove this measurement';
        discard.onclick=()=>{
          wristImages.delete(saved);reviewedWrists.delete(id);retained.splice(retained.indexOf(saved),1);
          for(const other of retained){
            if(saved.requested_change && other.retry_checks)other.retry_checks=other.retry_checks.filter(c=>c.goal_id!==saved.requested_change.id);
            if(other.identity_corrections)other.identity_corrections=other.identity_corrections.filter(c=>c.earlier_measurement_id!==id);
          }
          item.remove();el('manual-history').hidden=!el('manual-measurements').childElementCount;
        };
        item.open=true;item.append(title,box,discard);
        el('manual-measurements').prepend(item);el('manual-history').hidden=false;
      };
    }catch(error){message.textContent=error.message;start.disabled=false;}
  };
  return section;
}

function inspectPairedLandmarks(){
  const label=document.createElement('label'),select=document.createElement('select'),views=[];
  label.textContent='Inspect arm landmarks ';
  select.add(new Option('All arm landmarks','all'));
  select.add(new Option('Original frames','original'));
  for(const side of ['left','right'])for(const joint of ['shoulder','elbow','wrist']){
    select.add(new Option(side+' '+joint,side+'_'+joint));
  }
  label.append(select);
  function draw({canvas,source,points,note}){
    const ctx=canvas.getContext('2d'),key=select.value;
    ctx.drawImage(source,0,0);note.textContent='';
    if(key==='original')return;
    if(key==='all'){drawArmPoints(canvas,points);return;}
    const xy=points[key],name=key.replace('_',' ');
    if(!xy || !xy.every(v=>Number.isFinite(v) && v>=0 && v<=1)){
      note.textContent=name+' unavailable in this frame.';return;
    }
    const x=xy[0]*canvas.width,y=xy[1]*canvas.height;
    ctx.save();ctx.beginPath();ctx.arc(x,y,9,0,Math.PI*2);
    ctx.lineWidth=5;ctx.strokeStyle='#151515';ctx.stroke();
    ctx.lineWidth=2;ctx.strokeStyle=key.startsWith('left')?'#60e1cc':'#ffb867';ctx.stroke();ctx.restore();
    note.textContent='Ring marks the estimated '+name+'.';
  }
  select.onchange=()=>views.forEach(draw);
  function add(figure,points){
    const canvas=figure.querySelector('canvas'),source=canvas.cloneNode(),note=document.createElement('span');
    source.getContext('2d').drawImage(canvas,0,0);
    figure.append(note);
    const view={canvas,source,points,note};
    views.push(view);draw(view);
  }
  return {label,select,add};
}

el('pair').onclick=async()=>{
  const generation=run;
  const latest=recent[0].at(-1);
  if(!latest || !recent[1].length)return;
  const buffered=el('align-recent').checked;
  const pair=buffered?recentAlignedPair(...recent):null;
  if(buffered && !pair){
    el('paired').textContent='No pair within 250 ms of the newest camera sample. Wait for both cameras and compare again.';
    return;
  }
  const a=pair?.[0]??latest;
  const b=pair?.[1]??recent[1].reduce((best,s)=>Math.abs(a.ms-s.ms)<Math.abs(a.ms-best.ms)?s:best);
  const bracket=bracketSamples(a,recent[1]);
  async function figureFor(s,i){
    const bitmap=await createImageBitmap(s.blob);
    const figure=document.createElement('figure'), canvas=document.createElement('canvas'), caption=document.createElement('figcaption');
    canvas.width=bitmap.width;canvas.height=bitmap.height;canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
    caption.textContent='Camera '+(i+1)+' · frame '+s.seq+' · '+(s.ms/1000).toFixed(3)+' s';
    figure.append(canvas,caption);return figure;
  }
  const figures=await Promise.all([a,b].map(figureFor));
  if(generation!==run)return;
  const summary=document.createElement('p');
  summary.textContent='Estimated sampling gap '+Math.round(Math.abs(a.ms-b.ms))+' ms (combined clock uncertainty ±'+Math.ceil(a.error+b.error)+' ms).';
  if(buffered)summary.textContent+=' Older image sampled '+Math.round(Math.max(latest.ms,recent[1].at(-1).ms)-Math.min(a.ms,b.ms))+' ms before the newest camera sample.';
  const save=document.createElement('button');
  save.textContent='Save calibration pair';
  save.disabled=Math.abs(a.ms-b.ms)+a.error+b.error>250;
  if(save.disabled)summary.textContent+=' Calibration needs a pair within 250 ms including uncertainty.';
  const roomId=room.id;
  const cameraPayload=()=>Promise.all([a,b].map(async (sample,i)=>{
      const jpeg=await jpegData(sample.blob);
      return {camera:i+1,camera_source:sample.source,frame:sample.seq,draw_ms:sample.ms,error_ms:sample.error,jpeg};
    }));
  save.onclick=async()=>{
    const cameras=await cameraPayload();
    if(generation!==run)return;
    const blob=new Blob([JSON.stringify({format:'dancecoach-calibration-pair-v1',room:roomId,cameras})],{type:'application/json'});
    const url=URL.createObjectURL(blob),link=document.createElement('a');
    link.href=url;link.download='pair-'+a.seq+'-'+b.seq+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  el('paired').replaceChildren(summary,...figures,save);
  if(save.disabled)return;
  const add=document.createElement('button'),notice=document.createElement('span');
  add.textContent='Add board pose';
  add.onclick=()=>boardAction(async current=>{
    const cameras=await cameraPayload();
    if(current!==run)return;
    notice.textContent=' Reading board corners…';
    try{
      const response=await api(base+'/'+roomId+'/board-pairs',room.viewer,{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({cameras})});
      const result=await response.json();
      if(current!==run)return;
      add.disabled=true;boardCount=result.count;floorPlanes.clear();roomFit=null;
      notice.textContent=' Added pose '+result.count+' with '+result.corners+' shared corners.';
      el('board-status').textContent=notice.textContent;
    }catch(error){notice.textContent=' '+error.message;throw error;}
  });
  const check=document.createElement('button');check.textContent='Check current camera fit';
  const floorButton=document.createElement('button');
  floorButton.textContent='Board is flat on floor · set floor reference';
  const inspectBoard=asFloor=>boardAction(async current=>{
    try{
      const fit=await roomCalibration(true),key=fitKey(fit);
      const cal=readCalibration(fit,roomId,[a.size,b.size],[a.source,b.source]);
      if(asFloor)floorPlanes.delete(key);
      const prior=boardChecks.get(key);
      if(prior && (a.seq<=prior.frames[0] || b.seq<=prior.frames[1]))throw Error('Compare a newer board pair for a new check.');
      const cameras=await cameraPayload();
      if(current!==run)return;
      const response=await api(base+'/'+roomId+'/board-check',room.viewer,{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({cameras})});
      const board=await response.json();
      if(current!==run)return;
      const result=checkBoardGeometry(cal,board,fit.square_mm);
      const entry={...result,frames:[a.seq,b.seq],draw_ms:[a.ms,b.ms],square_mm:fit.square_mm,
        camera_sources:[a.source,b.source],baseline_mm:fit.baseline_mm};
      boardChecks.set(key,entry);(timingLog.board_checks??=[]).push(entry);
      if(!result.passed || asFloor)floorPlanes.delete(key);
      if(result.passed && asFloor){
        const floor={...boardPlane(cal,board,fit.square_mm),frames:entry.frames};
        floorPlanes.set(key,floor);entry.floor_reference=floor;
      }
      const metrics=result.reconstructed+'/'+result.corners+' corners · '+
        (result.rms_px===null?'no reconstruction':result.rms_px.toFixed(2)+' px RMS')+' · '+
        (result.mean_edge_error_mm===null?'no reconstructed edges':result.mean_edge_error_mm.toFixed(2)+' mm mean edge error');
      const msg=(result.passed?'Board check passed':'Board check failed; depth measurements suspended for this fit')+' · '+metrics+'.'+(entry.floor_reference?' Floor reference set for subsequent wrist measurements.':'');
      notice.textContent=' '+msg;el('board-status').textContent=msg;
    }catch(error){notice.textContent=' '+error.message;throw error;}
  });
  check.onclick=()=>inspectBoard(false);floorButton.onclick=()=>inspectBoard(true);
  el('paired').append(add,check,floorButton,notice);
  el('paired').append(manualWristReview(roomId,[a,b],figureFor));
  if([a,b].some(s=>s.pose?.detected_up_to_two!==1))return;
  const inspector=inspectPairedLandmarks();
  [a,b].forEach((s,i)=>inspector.add(figures[i],s.pose.points));
  el('paired').append(inspector.label);
  const solve=document.createElement('button'),result=document.createElement('p');
  solve.textContent='Same dancer in both views · estimate wrist depth';
  solve.onclick=async()=>{
    result.replaceChildren();
    try{
      const cal=readCalibration(await roomCalibration(),roomId,[a.size,b.size],[a.source,b.source]);
      const arms=measureArms(cal,name=>[a,b].map(s=>s.pose.points[name]));
      const parts=[];
      for(const side of ['left','right']){
        const {point}=arms[side];
        parts.push(point?side+' wrist depth '+(point.xyz[2]/10).toFixed(1)+' cm (reprojection error '+
          point.error.toFixed(1)+' px, ray angle '+point.angle.toFixed(1)+'°)':side+' wrist depth unavailable');
      }
      result.textContent='Camera 1 optical-axis depth · '+parts.join(' · ')+'. Same dancer confirmed by reviewer. Reprojection error measures agreement between views.'+
        reachSummary(arms);
      result.append(stereoDiscussion(roomId,arms,[a,b],figures,{inspector}));
    }catch(error){result.textContent=error.message;}
  };
  el('paired').append(solve,result);
  if(!bracket || (b!==bracket.before && b!==bracket.after))return;
  const third=b===bracket.before?bracket.after:bracket.before;
  const extra=await figureFor(third,1);
  inspector.add(extra,third.pose.points);
  if(!solve.isConnected)return;
  const details=document.createElement('details'),heading=document.createElement('summary');
  heading.textContent='Inspect wrist motion between the two camera 2 samples';
  const adjust=document.createElement('button'),reading=document.createElement('p');
  adjust.textContent='Same dancer in all three frames · estimate time-aligned depth';
  adjust.onclick=async()=>{
    try{
      const cal=readCalibration(await roomCalibration(),roomId,[a.size,b.size],[a.source,b.source]);
      const arms=measureArms(cal,name=>[a.pose.points[name],interpolateWrist(bracket,name)]);
      const parts=Object.entries(arms).map(([side,arm])=>side+' wrist '+(arm.point?arm.depth_cm.toFixed(1)+' cm':'unavailable'));
      reading.textContent='Estimated depth at camera 1 frame '+a.seq+' · '+parts.join(' · ')+
        '. Assumes straight, constant-speed landmark motion in camera 2 between frames '+bracket.before.seq+' and '+bracket.after.seq+'.'+
        reachSummary(arms);
      const companionFigures=bracket.before===b?[figures[1],extra]:[extra,figures[1]];
      reading.append(stereoDiscussion(roomId,arms,[a,bracket.before,bracket.after],[figures[0],...companionFigures],{inspector}));
    }catch(error){reading.textContent=error.message;}
  };
  details.append(heading,extra,adjust,reading);el('paired').append(details);
};

function renderRequest(){
  const slot=Number(el('subject').value), saved=requests[slot-1];
  el('baseline').disabled=busy;el('retry').disabled=busy || !saved;
  el('request-label').textContent=saved ? 'Camera '+slot+' · original frame '+saved.frame.seq+' · '+saved.change : '';
  el('comparison').replaceChildren();
  if(!saved?.comparison)return;
  const {reply,images}=saved.comparison;
  const p=document.createElement('p');p.textContent='Requested change: '+reply.change+' · '+reply.answer;el('comparison').append(p);
  const scope=document.createElement('p');scope.textContent='Camera roll or a change in viewpoint can alter wrist height in the image even when the dancer stays still.';el('comparison').append(scope);
  for(const [i,image] of images.entries()){
    const figure=document.createElement('figure'), caption=document.createElement('figcaption'), canvas=document.createElement('canvas');
    caption.textContent=(i?'Retry':'Original')+' · camera '+slot+' · frame '+image.seq+' · '+reply.events[i].received_s.toFixed(2)+' s';
    figure.append(canvas,caption);el('comparison').append(figure);
    createImageBitmap(image.blob).then(bitmap=>{
      canvas.width=bitmap.width;canvas.height=bitmap.height;canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
    });
  }
}
async function review(isRetry){
  const slot=Number(el('subject').value), generation=run, frame=windows[slot-1].at(-1), saved=requests[slot-1];
  const change=el('change').value.trim();
  if(!frame || (!isRetry && !change) || (isRetry && (!saved || frame.seq<=saved.frame.seq))){
    el('request-label').textContent=isRetry?'Wait for a later analyzed retry frame.':'Enter a change and enable pose estimation on a frame with a visible dancer.';return;
  }
  busy=true;renderRequest();
  try {
    const route=isRetry?'compare-retry':'request-change';
    const body=isRetry?{frame:frame.seq,revision:saved.revision}:{frame:frame.seq,change};
    const reply=await (await api(base+'/'+room.id+'/'+slot+'/'+route,room.viewer,{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
    if(generation!==run)return;
    if(isRetry)saved.comparison={reply,images:[saved.frame,frame]};
    else requests[slot-1]={frame,change,revision:reply.revision};
  } catch(error){if(generation===run)el('chat-status').textContent=error.message;}
  finally{if(generation===run){busy=false;renderRequest();}}
}
el('baseline').onclick=()=>review(false);
el('retry').onclick=()=>review(true);

enablePhraseChat(async(slot,body,signal,followupTo)=>{
  const log=timingLog,start=performance.now();
  const entry={camera:slot,status:'pending',turn_id:crypto.randomUUID()};
  if(followupTo)entry.followup_to_turn_id=followupTo;
  entry.original_wrist_disputed=body.original_wrist_disputed;
  entry.original_bounds=[body.original[0].frame,body.original.at(-1).frame];
  if(body.retry){
    entry.performer_status=body.performer_status;
    entry.retry_wrist_disputed=body.retry_wrist_disputed;
    entry.phrase_bounds=[body.original[0].frame,body.original.at(-1).frame,body.retry[0].frame,body.retry.at(-1).frame];
  }
  log.phrase_questions.push(entry);
  function recordCancellation(){
    entry.status='cancelled';
    entry.elapsed_to_cancel_ms=Math.round(performance.now()-start);
    if(['original_note_review','original_wrist_review'].includes(signal.reason))entry.cancel_reason=signal.reason;
  }
  signal.addEventListener('abort',recordCancellation,{once:true});
  try{
    const response=await api(base+'/'+room.id+'/'+slot+'/phrase-chat',room.viewer,{method:'POST',signal,
      headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const reply=await response.json();
    signal.throwIfAborted();
    entry.status='answered';
    entry.dialogue={question:body.question,answer:reply.answer};
    entry.producer=reply.producer;
    entry.evidence=reply.events.map(e=>{
      const observations=log.observations[slot-1];
      const frame=observations.find(row=>row.frame===e.last_frame);
      const hasPeak=!['unmeasured foot contact','reviewer contact interpretation'].includes(reply.producer?.answer_method) && Number.isInteger(e.peak_frame);
      const peak=hasPeak?observations.find(row=>row.frame===e.peak_frame):null;
      return {interval:e.id,first_frame:e.first_frame,last_frame:e.last_frame,
        had_reviewer_note:!!body[e.id+'_note'],
        sampled_peak:hasPeak?{frame:e.peak_frame,clock_error_ms:peak?.clock_error_ms??null,
          age_at_server_question_ms:peak?.draw_ms!=null?reply.question_room_ms-peak.draw_ms:null,
          age_at_server_answer_ms:peak?.draw_ms!=null?reply.answer_room_ms-peak.draw_ms:null}:null,
        age_basis:'last snapshot in cited interval',clock_error_ms:frame?.clock_error_ms??null,
        age_at_server_question_ms:frame?.draw_ms!=null?reply.question_room_ms-frame.draw_ms:null,
        age_at_server_answer_ms:frame?.draw_ms!=null?reply.answer_room_ms-frame.draw_ms:null};
    });
    return {...reply,reviewTiming:{room_id:log.room_id,camera:slot,turn_id:entry.turn_id,producer:entry.producer,
      question_room_ms:reply.question_room_ms,answer_room_ms:reply.answer_room_ms,
      laptop_question_to_reply_ms:Math.round(performance.now()-start),evidence:entry.evidence}};
  }catch(error){
    if(!signal.aborted){
      entry.status='failed';
      entry.elapsed_to_failure_ms=Math.round(performance.now()-start);
    }
    throw error;
  }finally{
    signal.removeEventListener('abort',recordCancellation);
    if(entry.status==='answered')entry.laptop_question_to_reply_ms=Math.round(performance.now()-start);
  }
},(slot,bounds,previous,current,kind)=>{
  for(const turn of timingLog?.phrase_questions??[]){
    const range=kind==='original-wrist'?turn.original_bounds:turn.phrase_bounds;
    if(turn.camera!==slot || turn.status!=='answered' || range?.length!==bounds.length ||
       !bounds.every((n,i)=>range[i]===n))continue;
    const field=kind==='original-wrist'?'later_original_wrist_reviews':
      kind==='retry-wrist'?'later_wrist_reviews':'later_identity_reviews';
    (turn[field]??=[]).push({previous,current});
  }
},(slot,interval,first,last,revision)=>{
  for(const turn of timingLog?.phrase_questions??[]){
    if(turn.camera!==slot || turn.status!=='answered' || !turn.evidence?.some(e=>e.had_reviewer_note &&
      e.interval===interval && e.first_frame===first && e.last_frame===last))continue;
    (turn.later_note_revisions??={})[interval]=revision;
  }
});

function jpegData(blob){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader();
    reader.onload=()=>resolve(reader.result);
    reader.onerror=()=>reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

el('download-timing').onclick=()=>downloadTiming(false);
el('download-wrists').onclick=()=>downloadTiming(true);
if(el('save-marked'))el('save-marked').onclick=()=>downloadTiming(false,true);
async function downloadTiming(includeImages,includeMarked=false){
  if(!timingLog)return;
  const log=timingLog, generation=run;
  let marks;
  if(includeMarked){
    try{marks=await packMarkedRepetitions(log.room_id);}
    catch(error){status.textContent=error.message;return;}
    if(generation!==run)return;
  }
  let counts=log.counts_at_close??null;
  if(room)try {counts=await (await api(base+'/'+room.id+'/counts',room.viewer)).json();}
  catch(error){if(run===generation)status.textContent=error.message;return;}
  if(run!==generation)return;
  const observations=log.observations.map((rows,i)=>counts?rows.filter(r=>r.frame<=counts[i]):rows);
  const summary=observations.map((rows,i)=>{
    const received=counts?.[i];
    if(!received)return null;
    return cameraFreshness(rows,received);
  });
  const report=structuredClone({...log,observations,incoming_at_export:counts,camera_summary:summary});
  if(criterion){
    const {side,unit,minimum,uncertainty,sample_error,recorded_at}=criterion;
    report.rehearsal_criterion={side,unit,minimum,uncertainty,sample_error,recorded_at};
    if(el('include-transcript').checked){
      const {phrase,timing_cue,basis}=criterion;
      Object.assign(report.rehearsal_criterion,{phrase,timing_cue,basis});
    }
  }
  if(marks)report.marked_repetitions=marks;
  if(!el('include-transcript').checked){
    for(const turn of report.phrase_questions)delete turn.dialogue;
  }
  if(includeImages){
    try{
      await Promise.all(log.manual_wrists.map(async (row,i)=>{
        report.manual_wrists[i].camera_images=await Promise.all(wristImages.get(row).map(jpegData));
      }));
    }catch{status.textContent='Could not read the retained camera images.';return;}
    if(run!==generation)return;
  }
  const blob=new Blob([JSON.stringify(report,null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob),a=document.createElement('a');
  a.href=url;a.download=includeMarked?'dancecoach-marked-repetitions.json':includeImages?'dancecoach-wrist-review.json':'dancecoach-room-timing.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
