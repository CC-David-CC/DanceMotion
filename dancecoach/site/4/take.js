import {updateRaiseRequest} from './raise-request.js';
import {poseStills} from './pose-stills.js';
import {matchShoulders} from '../9/live/inspect-pose.js';
const select = document.querySelector('#take');
const video = document.querySelector('video');
const analyze = document.querySelector('#analyze');
const status = document.querySelector('[role=status]');
const section = document.querySelector('section');
const slider = document.querySelector('#frame');
const output = document.querySelector('#measurement');
const base = '/dancecoach/private/takes';
const locationParams=new URLSearchParams(location.hash.slice(1));
const selectedId=locationParams.get('take');
const ticket=locationParams.get('ticket');
window.addEventListener('hashchange',()=>location.reload());
const remove=document.querySelector('#delete-take');
let reviewOnly=false;
let controller;
let timer;
let rows = [];
let history = [];
let endOfReplay=null;
video.addEventListener('timeupdate',()=>{
  if(endOfReplay!==null && video.currentTime>=endOfReplay){video.pause();video.currentTime=endOfReplay;endOfReplay=null;}
});

async function request(path, options) {
  const response = await fetch(path, {cache: 'no-store', ...options});
  if ((reviewOnly || ticket) && [401,403,404].includes(response.status))
    throw Error('This review link is unavailable. Create a fresh link on the recording device.');
  if (!response.ok) throw Error('Request failed (' + response.status + ').');
  return response;
}

const poseChoice=document.querySelector('#pose-choice');
let poseFrame,previousMatch=null,lostPose=null,reviewOrigin=null;
const reviewed=new Map(),resume=document.querySelector('#resume-pose');
const compare=document.querySelector('#compare-poses'),stills=document.querySelector('#pose-stills');
let imageRevision=0;
function clearStills(){
  imageRevision++;stills.replaceChildren();compare.disabled=false;
}
compare.onclick=async()=>{
  const generation=++imageRevision,row=rows[Number(slider.value)],number=Number(poseChoice.value);
  const origin=reviewed.get(row.frame)?.number===number?reviewed.get(row.frame).origin:lostPose;
  if(!origin || !number)return;
  compare.disabled=true;
  try{
    const images=await poseStills(video.src,[{row:rows[origin.frame],number:origin.number},{row,number}]);
    if(imageRevision===generation)stills.replaceChildren(...images);
  }catch(error){if(imageRevision===generation)stills.textContent=error.message;}
  finally{if(imageRevision===generation)compare.disabled=false;}
};
resume.onclick=()=>{
  const frame=Number(slider.value),number=Number(poseChoice.value);
  if(!lostPose || !number || frame<=lostPose.frame)return;
  const prior=reviewed.get(frame);
  reviewed.set(frame,{origin:lostPose,number,revision:(prior?.revision??0)+1,
    superseded:prior?.number??null});
  showFrame();
};
const follow=document.querySelector('#follow-pose'), tracking=document.querySelector('#tracking');
function resetMatch(){
  clearStills();previousMatch=null;reviewOrigin=null;tracking.textContent='';
}
follow.onclick=()=>{
  const frame=Number(slider.value), start=rows[frame], number=Number(poseChoice.value);
  let next=frame+1;
  while(next<rows.length && !rows[next].pose_sample)next++;
  const end=rows[next];
  const slot=t=>Math.floor((t+1e-6)*10);
  const consecutive=end && slot(end.time_s)===slot(start.time_s)+1 &&
    end.size.every((n,i)=>n===start.size[i]);
  const assignment=consecutive?matchShoulders(start.pose_sample.candidates,end.pose_sample.candidates??[],end.size):null;
  if(!assignment){
    if(end)lostPose={frame,number};
    follow.disabled=true;resume.hidden=true;compare.hidden=true;clearStills();
    tracking.textContent=end?'Tracking stopped before '+end.time_s.toFixed(3)+' s. The next sample has no unique match for both dancers.':'End of sampled poses.';
    return;
  }
  const retainedReview=reviewOrigin;
  slider.value=next;showFrame();poseChoice.value=String(assignment[number-1]+1);showFrame();
  previousMatch={frame,number};reviewOrigin=retainedReview;
  tracking.textContent=(reviewOrigin?'Following the reviewer’s corrected selection. ':'')+'Matched pose '+number+' at '+start.time_s.toFixed(3)+' s to pose '+poseChoice.value+
    ' at '+end.time_s.toFixed(3)+' s using shoulder positions.';
};
function showFrame() {
  endOfReplay=null;
  const row = rows[Number(slider.value)];
  video.currentTime = row.time_s;
  const sample=row.pose_sample, stamp=row.time_s.toFixed(3)+' s · ';
  const candidates=sample?.candidates??[];
  const ambiguous=candidates.length>1;
  if(row!==poseFrame){
    resetMatch();poseFrame=row;
    poseChoice.replaceChildren(new Option('Choose a pose',''));
    if(ambiguous)candidates.forEach((points,i)=>{
      const shoulders=[points.left_shoulder,points.right_shoulder].filter(Boolean);
      const location=shoulders.length?' · shoulders at '+Math.round(100*shoulders.reduce((s,p)=>s+p[0],0)/shoulders.length)+'% of image width':'';
      poseChoice.add(new Option('Pose '+(i+1)+location,String(i+1)));
    });
  }
  document.querySelector('#pose-label').hidden=!ambiguous;
  const selected=Number(poseChoice.value);
  const detection=ambiguous?(selected?'Selected pose '+selected+' in this frame.':'Two candidate poses. Choose one to inspect its wrist.') : sample ? (sample.detected?'Pose detected.':'No pose detected in this sample.') :
    'Pose detection unavailable for this frame.';
  const diagnostic=document.querySelector('#diagnostic').checked;
  follow.hidden=!ambiguous || !selected || diagnostic;follow.disabled=false;
  const decision=reviewed.get(row.frame);
  const sameOrigin=decision && lostPose && decision.origin.frame===lostPose.frame && decision.origin.number===lostPose.number;
  resume.hidden=diagnostic || !selected || !lostPose || row.frame<=lostPose.frame || (sameOrigin && decision.number===selected);
  compare.hidden=resume.hidden && !(decision && decision.number===selected && !diagnostic);
  if(!resume.hidden)resume.textContent=(decision?'Correct match':'Confirm same dancer')+' · pose '+lostPose.number+' at '+
    rows[lostPose.frame].time_s.toFixed(3)+' s → pose '+selected+' here';
  if(decision && decision.number===selected && !diagnostic){
    const origin=decision.origin;
    reviewOrigin={start_frame:origin.frame,start_pose:origin.number,resumed_frame:row.frame,resumed_pose:selected,revision:decision.revision};
    previousMatch={...origin,reviewer_confirmed:true,revision:decision.revision,superseded_number:decision.superseded};
    tracking.textContent='Reviewer linked pose '+origin.number+' at '+rows[origin.frame].time_s.toFixed(3)+' s to pose '+
      selected+' here.'+(decision.superseded?' Supersedes the earlier choice of pose '+decision.superseded+'.':'')+
      ' Identity during the gap is unresolved.';
  }
  const points=diagnostic?row.pixel_xy:Object.fromEntries(Object.entries(ambiguous?(candidates[selected-1]??{}):(sample?.points??{})).map(
    ([name,xy])=>[name,xy.map((v,i)=>v*row.size[i])]));
  const wrist=Object.entries(points).find(([name])=>/wrist/i.test(name));
  output.textContent=stamp+detection+(wrist?' '+(diagnostic?'Raw checkpoint prediction':'Sampled landmark')+
    ' · '+wrist[0]+' at ('+wrist[1].map(v=>v.toFixed(1)).join(', ')+') px.':'');

}

async function refresh(method = 'GET') {
  clearTimeout(timer);
  controller?.abort();
  controller = new AbortController();
  const signal = controller.signal;
  const path = base + '/' + encodeURIComponent(select.value);
  analyze.disabled = true;
  try {
    const job = await (await request(path + '/analysis' + (method==='POST'?'?include_raises=true':''), {method, signal})).json();
    if (job.status === 'ready') {
      const body = await (await request(path + '/observations', {signal})).text();
      reviewed.clear();lostPose=null;resetMatch();
      rows = body.trim().split('\n').map(line => JSON.parse(line));
      slider.max = rows.length - 1;
      slider.value = 0;
      section.hidden = false;
      showFrame();
      const raises=rows[0].raise_analysis;
      updateRaiseRequest(select.value,raises);
      analyze.disabled=reviewOnly || (raises?.version??0)>=5;
      analyze.textContent=analyze.disabled?'Analyze my take':'Update pose analysis';
      status.textContent=rows.length+' frames analyzed.'+(raises?' Wrist raises sampled at '+raises.sampling_hz+' Hz.':'')+(raises?.version>=4?' Pose detected in '+raises.pose_detections+' of '+raises.pose_samples+' sampled frames.':'')+(raises?.ambiguous_samples?' Two poses appeared in '+raises.ambiguous_samples+' samples. Per-dancer repetition counts are unavailable.':'');
    } else if (job.status === 'unrequested') {
      status.textContent = reviewOnly?'Replay is ready. Start analysis on the recording device to discuss this take.':'Choose Analyze my take to process this recording.';
      analyze.textContent='Analyze my take';analyze.disabled = reviewOnly;
      if(reviewOnly)timer=setTimeout(refresh,5000);
    } else if (job.status === 'queued' || job.status === 'running') {
      status.textContent = job.status === 'queued' ? 'Waiting for the worker…' : 'Analyzing frames…';
      timer = setTimeout(refresh, 2000);
    } else {
      status.textContent = 'Analysis failed for this recording.';
    }
  } catch (error) {
    if (!signal.aborted) status.textContent = error.message;
  }
}

function openTake() {
  updateRaiseRequest(null,null);
  remove.hidden=reviewOnly;
  reviewed.clear();lostPose=null;resetMatch();
  endOfReplay=null;
  history = [];
  document.querySelector('#diagnostic').checked=false;
  document.querySelector('#dialog').replaceChildren();
  document.querySelector('#chat button').disabled = false;
  section.hidden = true;
  rows = [];
  video.src = base + '/' + encodeURIComponent(select.value);
  video.hidden = false;
  refresh();
}

poseChoice.onchange=document.querySelector('#diagnostic').onchange=()=>{
  resetMatch();history=[];document.querySelector('#dialog').replaceChildren();
  refreshDiscussionMode++;document.querySelector('#chat button').disabled=false;
  showFrame();
};
let refreshDiscussionMode=0;
slider.addEventListener('input', showFrame);
select.addEventListener('change', ()=>{if(select.value)openTake();});
remove.onclick=async()=>{
  const id=select.value;
  if(reviewOnly || !id || !confirm('Delete submitted take '+id.slice(0,8)+' and its analysis? This also ends access through its review link.'))return;
  remove.disabled=true;select.disabled=true;
  try{
    await request(base+'/'+encodeURIComponent(id),{method:'DELETE'});
    clearTimeout(timer);controller?.abort();
    video.pause();video.removeAttribute('src');video.load();
    window.history.replaceState(null,'',location.pathname+location.search);
    location.reload();
  }catch(error){
    status.textContent=error.message;remove.disabled=false;select.disabled=false;
  }
};
analyze.addEventListener('click', () => refresh('POST'));
try {
  if(ticket){
    window.history.replaceState(null,'','#take='+encodeURIComponent(selectedId||'')+'&review=1');
    await request(base+'/'+encodeURIComponent(selectedId)+'/open-review',{method:'POST',headers:{Authorization:'Bearer '+ticket}});
  }
  reviewOnly=Boolean(ticket || locationParams.get('review')==='1');
  if(reviewOnly){
    await request(base+'/'+encodeURIComponent(selectedId)+'/analysis');
    select.add(new Option('Shared take '+selectedId.slice(0,8),selectedId));
    analyze.hidden=true;openTake();
  }else{
    const takes = await (await request(base)).json();
    for (const take of takes) select.add(new Option(take.id.slice(0, 8), take.id));
    if(selectedId && !takes.some(t=>t.id===selectedId)){
      select.add(new Option('Select another take',''),0);select.value='';
      select.disabled=!takes.length;status.textContent='This take is unavailable in this browser.';
    }else if(takes.length){
      if(selectedId)select.value=selectedId;
      select.disabled=false;openTake();
    }else status.textContent='Submit a recording on Page 3 to see it here.';
  }
} catch (error) {
  status.textContent = error.message;
}

document.querySelector('#chat').addEventListener('submit', async event => {
  event.preventDefault();
  const form = event.currentTarget;
  const field = form.querySelector('textarea');
  const button = form.querySelector('button');
  const question = field.value.trim();
  if (!question) return;
  const signal = controller.signal, mode=refreshDiscussionMode;
  const frame = Number(slider.value);
  const poseNumber=Number(poseChoice.value)||null,originAtQuestion=reviewOrigin;
  button.disabled = true;
  try {
    const response = await request(base + '/' + encodeURIComponent(select.value) + '/chat', {
      method: 'POST', signal, headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question, history: history.slice(-4), frame, pose_number:poseNumber, previous_match:previousMatch, review_origin:reviewOrigin, checkpoint_diagnostic:document.querySelector("#diagnostic").checked})
    });
    const reply = await response.json();
    if (signal.aborted || mode!==refreshDiscussionMode) return;
    history.push({question, answer: [reply.answer,reply.sampling_note].filter(Boolean).join(' '), frame, cited_frames: reply.events.map(e => e.frame)});
    const turn = document.createElement('article');
    const prompt = document.createElement('strong');
    prompt.textContent = question;
    const answer = document.createElement('p');
    answer.textContent = reply.answer;
    turn.append(prompt, answer);
    if(originAtQuestion){
      const note=document.createElement('p');
      const {start_frame,start_pose,resumed_frame,resumed_pose,revision}=originAtQuestion;
      note.textContent='Reviewer decision '+revision+' · pose '+start_pose+' at '+rows[start_frame].time_s.toFixed(3)+
        ' s linked to pose '+resumed_pose+' at '+rows[resumed_frame].time_s.toFixed(3)+' s. The gap is unverified.';
      turn.append(note);
    }
    const source=rows[frame];
    if(source.pose_sample?.candidates?.length===2 && !poseNumber){
      const clarify=document.createElement('p');clarify.textContent='Which pose did you mean in this frame? ';
      for(const number of [1,2]){
        const pick=document.createElement('button');pick.textContent='Inspect pose '+number;
        pick.onclick=()=>{
          slider.value=frame;showFrame();poseChoice.value=String(number);
          poseChoice.dispatchEvent(new Event('change'));field.value=question;field.focus();
        };
        clarify.append(pick);
      }
      turn.append(clarify);
    }
    if(reply.sampling_note){
      const note=document.createElement('p');note.textContent=reply.sampling_note;turn.append(note);
    }
    for (const evidence of reply.events) {
      const seek = document.createElement('button');
      seek.textContent = 'See ' + evidence.time_s.toFixed(3) + ' s';
      seek.onclick = () => { resetMatch();slider.value = evidence.frame; showFrame(); if(evidence.selected_pose_number){poseChoice.value=String(evidence.selected_pose_number);showFrame();} };
      if(evidence.end_s!==undefined){
        seek.textContent=evidence.kind==='above_shoulder'?'Replay '+evidence.side+' wrist above shoulder':'Replay '+evidence.side+' raise '+evidence.repetition;
        seek.onclick=()=>{
          slider.value=evidence.frame;showFrame();
          endOfReplay=evidence.end_s;video.currentTime=evidence.start_s;
          video.play().catch(()=>{endOfReplay=null;});
        };
      }
      turn.append(seek);
    }
    document.querySelector('#dialog').append(turn);
    field.value = '';
  } catch (error) {
    if (!signal.aborted) status.textContent = error.message;
  } finally {
    if (!signal.aborted && mode===refreshDiscussionMode) button.disabled = false;
  }
});
