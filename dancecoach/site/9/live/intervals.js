import {completedRaises} from './raise-window.js';
import {highestSampledHold} from './sampled-hold.js';
import {pairCameraSamples} from './pair-camera-samples.js';
import {appendWristSpacing} from './wrist-spacing.js';
import {insideGap,addGapReplay} from './gap-replay.js';
import {packReviewMedia} from './review-media.js';
import {drawArmPoints} from './inspect-pose.js';
import {projectedArmRise} from './projected-arm.js';
// Two manually delimited repetitions, retained in this viewing tab for the active room.
const get = id => document.getElementById(id);
let active, original, retry, playback = 0;
const poseWindow=[[],[]];
function clearPoseWindow(){
  for(const frames of poseWindow)frames.length=0;
  get('raise-window-results')?.replaceChildren();
}
get('pose').addEventListener('change',()=>{if(!get('pose').checked)clearPoseWindow();});
if(get('find-raises'))get('find-raises').onclick=()=>{
  const panel=get('raise-window-results'),side=get('interval-side').value;
  panel.replaceChildren();
  if(!get('pose').checked){panel.textContent='Enable pose estimation to collect camera observations.';return;}
  for(const [i,frames] of poseWindow.entries()){
    const events=completedRaises(frames,side),label=document.createElement('p');
    const measured=frames.filter(f=>Number.isFinite(f.rises[side])).length;
    label.textContent='Camera '+(i+1)+' · '+events.length+' completed '+side+' wrist raises · '+measured+'/'+frames.length+' snapshots measurable.';
    panel.append(label);
    for(const event of events){
      const clip=frames.filter(f=>f.seq>=event.before.seq && f.seq<=event.returned.seq);
      const primary=clip.map(f=>({...f,time:(f.draw_ms-event.before.draw_ms)/1000,timeBasis:'phone sampling',height:f.heights[side],armRise:f.rises[side]}));
      for(const [f,o] of pairCameraSamples(primary,poseWindow[1-i])){
        f.other={seq:o.seq,blob:o.blob,gap:o.draw_ms-f.draw_ms,error:o.clock_error_ms+f.clock_error_ms,
          points:o.points,observation:{height:o.heights[side],pose_count:o.count}};
      }
      const matches=[original,retry].filter(t=>t?.slot===i+1 && t.frames[0].seq<=event.peak.seq && event.peak.seq<=t.frames.at(-1).seq);
      const button=document.createElement('button');
      button.type='button';
      button.textContent='Replay camera '+(i+1)+' · frames '+event.before.seq+'–'+event.returned.seq+
        (matches.length?' · peak inside marked '+matches[0].kind:'');
      button.onclick=()=>replay({kind:'Detected raise',side,slot:i+1,frames:primary,hasOther:poseWindow[1-i].length>0});
      panel.append(button);
    }
  }
};
const selections=new Map();
export function setTrackedPose(slot,origin){
  if(origin)selections.set(slot,origin);
  else selections.delete(slot);
}
const rehearsal=new URLSearchParams(location.search).has('rehearsal');
function readCriterion(){
  if(!rehearsal)return null;
  try{
    const setup=JSON.parse(sessionStorage.getItem('dancecoach.rehearsal.setup'));
    return setup && typeof setup.phrase==='string' && setup.phrase.trim() &&
      ['left','right'].includes(setup.side) && Number.isFinite(setup.minimum)?setup:null;
  }catch{return null;}
}
export const criterion=readCriterion();
export const rehearsalProtocol=criterion?.camera_count===2?'rehearsal-v2':'rehearsal-v1';
const relative=criterion?.unit==='arm_lengths';
const units=relative?'projected arm lengths':'percentage points of image height';
const measureKey=relative?'armRise':'height';
if(criterion){
  get('phrases').open=true;
  get('discussion').prepend(get('subject').closest('label'),get('phrases'));
  get('interval-side').value=criterion.side;
  get('criterion').textContent='Teacher’s criterion · '+criterion.phrase+(criterion.timing_cue?' · timing cue: '+criterion.timing_cue:'')+' · '+criterion.side+
    ' wrist · minimum increase '+criterion.minimum+ ' '+units+' · '+
    (criterion.uncertainty===null?'uncertainty unknown':'uncertainty ±'+criterion.uncertainty+ ' '+units+' ('+criterion.basis+')');
  if(Number.isFinite(criterion.sample_error)){
    get('criterion').textContent+=' · peak timing uses a per-sample height bound of ±'+criterion.sample_error+' '+units;
  }
}else if(new URLSearchParams(location.search).has('marked') && !rehearsal){
  get('phrases').open=true;
  get('discussion').prepend(get('subject').closest('label'),get('phrases'));
  get('phrases').querySelector('summary').textContent='Mark and replay two repetitions';
}else if(rehearsal){
  const link=document.createElement('a');
  link.href='../../10/';link.textContent='Set up the rehearsal in this tab';
  const message=document.createElement('p');
  message.append('This tab needs the teacher’s phrase and wrist criterion. ',link);
  get('create').before(message);
  get('criterion').textContent=message.firstChild.textContent;
}

function thresholdAssessment(change, complete, base=original, attempt=retry){
  if(!criterion)return '';
  if(base.wristDisputed || attempt.wristDisputed || ['different','uncertain'].includes(attempt.performerReviews.at(-1)))
    return ' Attribution of the requested wrist to the same dancer is unresolved.';
  const sources=new Set([...base.frames,...attempt.frames].map(f=>f.cameraSource).filter(Boolean));
  if(sources.size>1)return ' The primary camera source changed during or between the marked phrases. The teacher’s threshold judgment is uncertain.';
  const orientations=new Set([...base.frames,...attempt.frames].map(f=>f.imageOrientation).filter(Boolean));
  if(orientations.size>1)return ' The primary image orientation changed during or between phrases. The teacher’s threshold judgment is uncertain.';
  if(attempt?.viewStatus==='changed')return ' The reviewer reported a changed view. The teacher’s threshold cannot be judged across these views.';
  if(attempt?.viewStatus==='uncertain')return ' The reviewer could not confirm a comparable view. The teacher’s threshold judgment is uncertain.';
  const gap=Math.max(summary(base).maxGap,summary(attempt).maxGap);
  if(gap>1.5)return ' A '+gap.toFixed(2)+' s gap between samples makes the threshold judgment uncertain.';
  const edge=Math.max(summary(base).edgeGap,summary(attempt).edgeGap);
  if(edge>1.5)return ' A '+edge.toFixed(2)+' s gap at a marked interval boundary makes the threshold judgment uncertain.';
  if(!Number.isFinite(change) || !complete || !Number.isFinite(criterion.uncertainty))
    return ' Teacher’s threshold judgment is uncertain because the measurements or uncertainty bound are incomplete.';
  const digits=relative?3:2;
  const range=' With the stated difference bound, the sampled increase ranges from '+
    (change-criterion.uncertainty).toFixed(digits)+' to '+(change+criterion.uncertainty).toFixed(digits)+
    ' '+units+' against a minimum of '+criterion.minimum+'.';
  if(change-criterion.uncertainty>=criterion.minimum)
    return range+' The sampled increase meets the teacher’s threshold including the stated uncertainty.';
  if(change+criterion.uncertainty<criterion.minimum)
    return range+' The sampled increase falls below the teacher’s threshold including the stated uncertainty.';
  return range+' The uncertainty range crosses the teacher’s threshold. The result is inconclusive.';
}

function controls() {
  get('begin-original').disabled = !!active || (rehearsal && !criterion);
  get('begin-retry').disabled = !!active || !original;
  get('end-interval').disabled = !active || active.end!==undefined;
  get('interval-side').disabled = !!active || !!original || !!criterion;
  get('play-original').disabled = !original;
  get('play-retry').disabled = !retry;
  if(get('save-marked'))get('save-marked').disabled = !!active || !original;
  get('performer-check').hidden=!retry || !!active;
  get('original-wrist-check').hidden=!original || !!active;
  get('original-wrist-disputed').checked=!!original?.wristDisputed;
  get('retry-wrist-check').hidden=!retry || !!active;
  get('retry-wrist-disputed').checked=!!retry?.wristDisputed;
  get('interval-note').hidden=!active && !!(retry??original)?.wristDisputed;
  get('framing-review').hidden=!criterion || !retry || !!active;
  get('view-check').hidden=!criterion || !retry || !!active;
  get('phrase-review').hidden=!!active || !original;
  get('review-phrase').options[1].disabled=!retry;
  if(!retry)get('review-phrase').value='original';
  renderNotes();
}

const history=[];
const answerSources=new WeakMap();
let pending, reportIdentityChange, reportNoteChange, bindArchivedChat;
const archiveQuestions=new Map();
function cancelArchiveQuestions(base,reason){
  for(const [request,context] of archiveQuestions){
    if(base && context.base!==base)continue;
    request.abort(reason);
    context.button.disabled=false;
    context.status.textContent='The original was reviewed again. Ask again to use the updated review.';
    archiveQuestions.delete(request);
  }
}
function clearChat(){
  cancelArchiveQuestions();
  pending?.abort();
  history.length=0;
  get('phrase-chat').hidden=true;
  get('phrase-chat').reset();
  get('phrase-chat').querySelector('button').disabled=false;
  get('phrase-status').textContent='';
  get('phrase-answers').replaceChildren();
  get('identity-history')?.remove();
  get('retry-history')?.remove();
}
function clearRetryAnswers(identityReview,reviewType='dancer identity',includeOriginal=false){
  pending?.abort();
  get('phrase-chat').querySelector('button').disabled=false;
  get('phrase-status').textContent='';
  const answers=get('phrase-answers');
  while(answers.lastElementChild && (includeOriginal || answers.lastElementChild.dataset.retry==='true')){
    const article=answers.lastElementChild;
    if(identityReview){
      let archive=get('identity-history');
      if(!archive){
        archive=document.createElement('details');archive.id='identity-history';
        const summary=document.createElement('summary');summary.textContent='Earlier answers before reviewer corrections';
        archive.append(summary);answers.after(archive);
      }
      const note=document.createElement('p');
      note.textContent='Earlier answer. Subsequent '+reviewType+' review: '+identityReview+'.';
      article.prepend(note);
      article.querySelector('form')?.closest('details')?.remove();
      archive.insertBefore(article,archive.children[1]??null);
    }else article.remove();
    history.pop();
  }
}
export async function packMarkedRepetitions(roomId){
  if(active || !original)throw Error('Finish marking the repetition before saving.');
  const takes={original,retry};
  const intervals=Object.values(takes).filter(Boolean).map(take=>({
    id:take.kind,camera:take.slot,first_frame:take.frames[0].seq,last_frame:take.frames.at(-1).seq
  }));
  const timing={room_id:roomId,camera:original.slot};
  return {timing,intervals,replay_media:await packReviewMedia(intervals,takes,null)};
}

export function resetIntervals() {
  clearPoseWindow();
  clearChat();
  get('interval-other').hidden=true;
  playback++;
  clearTimeout(active?.timer);
  active = original = retry = null;
  resetFramingReview();
  get('interval-note').textContent = '';get('phrase-review').reset();
  get('sampled-holds').replaceChildren();
  get('interval-result').textContent = '';
  get('interval-caption').textContent = '';
  get('interval-canvas').width = 0;
  controls();
}

function begin(kind) {
  if (criterion && !get('pose').checked) {
    get('interval-note').textContent = 'Enable pose estimation before marking the phrase.';
    return;
  }
  const slot = Number(get('subject').value);
  if (kind === 'retry' && slot !== original.slot) {
    get('interval-note').textContent = 'Select camera '+original.slot+' to compare the same view.';
    return;
  }
  pending?.abort();
  get('phrase-chat').querySelector('button').disabled=false;
  get('phrase-chat').hidden=true;get('phrase-status').textContent='';
  const origin=kind==='original'?selections.get(slot):original.origin;
  get('sampled-holds').replaceChildren();
  active = {poseRequested:get('pose').checked,notes:[],otherFrames:[],origin,kind, slot, side:get('interval-side').value, frames:[], start:performance.now()};
  get('interval-note').textContent = 'Recording '+kind+' from camera '+slot+'. End the phrase after the movement.';
  if(origin)get('interval-note').textContent+=' Following pose '+origin.pose+' selected at frame '+origin.frame+'.';
  controls();
}

export function collectInterval(slot, seq, blob, pose, arrival, width, imageHeight, sampledAt, clockError, match=null, timing=null) {
  if(get('pose').checked){
    const count=pose?.detected_up_to_two,points=count===1?(pose.points??{}):{};
    const rises={},heights={};
    for(const side of ['left','right']){
      rises[side]=projectedArmRise(points,side,width,imageHeight);
      const shoulder=points[side+'_shoulder'],wrist=points[side+'_wrist'];
      heights[side]=shoulder && wrist ? 100*(shoulder[1]-wrist[1]) : null;
    }
    const frames=poseWindow[slot-1];
    frames.push({seq,blob,points,count,rises,heights,draw_ms:timing?.draw_ms,clock_error_ms:timing?.clock_error_ms,
      source:timing?.camera_source,orientation:Math.sign(width-imageHeight)});
    if(frames.length>120)frames.shift();
  }
  if (!active) return;
  active.poseRequested ||= get('pose').checked;
  const moment=sampledAt ?? arrival;
  const latestSample=moment+(sampledAt===null ? 0 : clockError);
  if(active.end!==undefined && (sampledAt===null || latestSample>active.end))return;
  const elapsed=(moment-active.start)/1000;
  if(moment-(sampledAt===null ? 0 : clockError)<active.start || moment>performance.now())return;
  const draw=timing?.draw_ms,error=timing?.clock_error_ms;
  if(slot!==active.slot){
    if(Number.isFinite(draw) && Number.isFinite(error) && active.otherFrames.length<120){
      const count=pose?.detected_up_to_two??null;
      const points=count===1?(pose.points??{}):{};
      const side=active.side,shoulder=points[side+'_shoulder'],wrist=points[side+'_wrist'];
      const observation={pose_count:count,height:shoulder && wrist?100*(shoulder[1]-wrist[1]):null,
        arm_rise:projectedArmRise(points,side,width,imageHeight)};
      active.otherFrames.push({seq,blob,arrival,draw_ms:draw,clock_error_ms:error,latestSample,points,observation});
    }
    return;
  }
  if(active.limitReached)return;
  if(elapsed<(active.frames.at(-1)?.time??0))return;
  const tracked=active.origin && active.origin===match?.origin?match.points:null;
  const ambiguous=!tracked && pose?.detected_up_to_two===2;
  const p = (active.origin?tracked:!ambiguous && pose?.points) || {}, side = active.side;
  const height = p[side+'_shoulder'] && p[side+'_wrist']
    ? 100*(p[side+'_shoulder'][1]-p[side+'_wrist'][1]) : null;
  const armRise = projectedArmRise(p, side, width, imageHeight);
  const imageOrientation=width>0 && imageHeight>0
    ? (width===imageHeight?'square':width>imageHeight?'landscape':'portrait') : null;
  active.frames.push({seq,blob,draw_ms:draw,clock_error_ms:error,imageOrientation,cameraSource:timing?.camera_source,height,armRise,tracked,points:p,multiplePoses:ambiguous,latestSample,time:elapsed,sampleClockBoundMs:sampledAt!==null && Number.isFinite(error) ? clockError : null,timeBasis:sampledAt===null ? 'laptop retrieval' : 'phone sampling'});
  if (active.frames.length === 120){
    active.limitReached=true;
    endPhrase();
  }
}

function summary(rep) {
  const valid = rep.frames.filter(f=>f[measureKey]!==null);
  const sequenceCount=rep.frames.at(-1).seq-rep.frames[0].seq+1;
  const maxGap=rep.frames.reduce((gap,f,i)=>i?Math.max(gap,f.time-rep.frames[i-1].time):gap,0);
  const edgeGap=Math.max(rep.frames[0].time,(rep.end-rep.start)/1000-rep.frames.at(-1).time);
  return {sequenceCount,maxGap,edgeGap,peak:valid.length ? valid.reduce((a,b)=>a[measureKey]>=b[measureKey]?a:b) : null, count:valid.length};
}

function pairViews(take){
  take.hasOther=take.otherFrames.length>0;
  for(const [frame,other] of pairCameraSamples(take.frames,take.otherFrames)){
    frame.other={seq:other.seq,blob:other.blob,gap:other.draw_ms-frame.draw_ms,
      afterEndMs:Math.max(0,other.arrival-take.end),
      error:frame.clock_error_ms+other.clock_error_ms,points:other.points,observation:other.observation};
  }
  take.gaps=[];
  for(let i=1;i<take.frames.length;i++){
    const left=take.frames[i-1],right=take.frames[i];
    if(!Number.isFinite(left.draw_ms) || right.draw_ms-left.draw_ms<=1500)continue;
    const frames=take.otherFrames.filter(f=>insideGap(left,right,f))
      .map(f=>({frame:f.seq,draw_ms:f.draw_ms,clock_error_ms:f.clock_error_ms,blob:f.blob}));
    if(frames.length)take.gaps.push({first:left.seq,last:right.seq,frames});
  }
  take.otherFrames=[];
}

function pairedHeights(take){
  let measured=0, opposite=0, first=null;
  for(const frame of take.frames){
    const other=frame.other?.observation;
    if(!Number.isFinite(frame.height) || other?.pose_count!==1 || !Number.isFinite(other.height))continue;
    measured++;
    if(frame.height*other.height>=0)continue;
    opposite++;
    first??={primary_frame:frame.seq,other_frame:frame.other.seq,primary_height:frame.height,
      other_height:other.height,gap_ms:frame.other.gap,error_ms:frame.other.error};
  }
  return {measured,opposite,first};
}

function appendViewEvidence(container,take,comparison){
  if(!comparison.first)return;
  const pair=comparison.first;
  const text=document.createElement(container.tagName==='P'?'span':'p'), link=document.createElement('button');
  const describe=h=>Math.abs(h).toFixed(1)+'% of image height '+(h>0?'above':'below')+' the shoulder';
  text.textContent=' The '+take.side+' wrist appeared on opposite sides of shoulder height in '+
    comparison.opposite+' of '+comparison.measured+' measurable pairs. Camera '+take.slot+' showed it '+
    describe(pair.primary_height)+' and camera '+(3-take.slot)+' showed it '+describe(pair.other_height)+
    '. These are image measurements. Dancer identity across views and physical wrist height are unverified.';
  link.type='button';
  link.textContent='Compare camera '+take.slot+' frame '+pair.primary_frame+' with camera '+(3-take.slot)+' frame '+pair.other_frame;
  link.onclick=()=>replay(take,pair.primary_frame);
  container.append(text,' ',link);
}

function archiveRetry(take){
  let archive=get('retry-history');
  if(!archive){
    archive=document.createElement('details');archive.id='retry-history';
    const title=document.createElement('summary');title.textContent='Earlier retries';
    archive.append(title);get('phrase-answers').after(archive);
  }
  const entry=document.createElement('section'), replayButton=document.createElement('button');
  replayButton.type='button';
  replayButton.textContent='Replay earlier retry · camera '+take.slot+' · frames '+take.frames[0].seq+'–'+take.frames.at(-1).seq;
  replayButton.onclick=()=>replay(take);
  entry.append(replayButton);
  for(const [i,note] of take.notes.entries()){
    const line=document.createElement('p');
    line.textContent=(i===take.notes.length-1?'Final reviewer note':'Superseded reviewer note')+' · '+note;
    entry.append(line);
  }
  const articles=[...get('phrase-answers').children].filter(a=>a.dataset.retry==='true');
  const answers=document.createElement('div');
  answers.append(...articles);
  const conversation=history.splice(history.length-articles.length,articles.length);
  const form=document.createElement('form'), label=document.createElement('label');
  const field=document.createElement('textarea'), button=document.createElement('button'), status=document.createElement('p');
  label.textContent='Ask about this earlier retry';
  field.required=true;field.maxLength=500;label.append(field);
  button.textContent='Ask coach';status.setAttribute('role','status');
  form.append(label,button);
  entry.append(answers,form,status);
  bindArchivedChat(form,answers,status,conversation,{original,retry:take});
  archive.append(entry);
}

function finish(limit=false) {
  get('interval-other').hidden=true;
  playback++;get('interval-canvas').width=0;get('interval-caption').textContent='';
  const take=active;
  take.end??=performance.now();
  clearTimeout(take.timer);
  active=null;
  if (take.frames.length<2) {
    get('interval-note').textContent='At least two new camera snapshots are needed. Mark the phrase again.';
    if(retry)compareRetry();
    get('phrase-chat').hidden=!original;controls();return;
  }
  resetFramingReview();
  pairViews(take);
  if (take.kind==='original') {
    clearChat();
    original=take; retry=null;
  } else {
    if(retry)archiveRetry(retry);
    retry=take;
  }
  const {peak,count,sequenceCount}=summary(take);
  const n=take.frames.length;
  get('interval-note').textContent=(limit?'Snapshot limit reached. ':'')+take.kind+' · camera '+take.slot+
    ' · '+count+' of '+n+' snapshots with visible '+take.side+(relative?' wrist, elbow and shoulder.':' wrist and shoulder.');
  if(!take.poseRequested)get('interval-note').textContent=take.kind+' · reviewer-marked interval · camera '+take.slot+' · '+n+' snapshots.';
  const ambiguous=take.frames.filter(f=>f.multiplePoses).length;
  if(ambiguous)get('interval-note').textContent+=' Multiple poses made wrist attribution uncertain in '+ambiguous+' snapshot(s).';
  if(take.origin)get('interval-note').textContent+=' Pose '+take.origin.pose+' from frame '+take.origin.frame+
    ' associated in '+take.frames.filter(f=>f.tracked).length+'/'+n+' snapshots.';
  const paired=take.frames.filter(f=>f.other).length;
  if(paired)get('interval-note').textContent+=' Camera '+(3-take.slot)+' paired on '+paired+'/'+n+' snapshots.';
  const otherMeasure=relative?'arm_rise':'height';
  const complementary=take.frames.filter(f=>f[measureKey]===null && Number.isFinite(f.other?.observation[otherMeasure])).length;
  if(complementary)get('interval-note').textContent+=' Only camera '+(3-take.slot)+' had the requested wrist measurement on '+
    complementary+' paired snapshot(s). Identity across views is unverified.';
  if(sequenceCount>n)get('interval-note').textContent+=' Missing from this interval: '+(sequenceCount-n)+' camera sequence frame(s).';
  if (peak) {
    const value = peak.armRise;
    get('interval-note').textContent += value === null
      ? ' Arm-relative height unavailable at the peak frame.'
      : value===0 ? ' At frame '+peak.seq+', the wrist was level with its shoulder in the image.'
      : ' At frame '+peak.seq+', the wrist was '+Math.abs(value).toFixed(2)+' projected arm lengths '+
        (value < 0 ? 'below' : 'above')+' its shoulder. Turning toward the camera can change this estimate.';
  }
  const late=take.frames.filter(f=>f.other?.afterEndMs>0);
  if(late.length){
    const inspect=document.createElement('button'),first=late[0];
    inspect.textContent='Inspect camera '+(3-take.slot)+' frame '+first.other.seq+' received after the end mark';
    inspect.onclick=()=>replay(take,first.seq);
    get('interval-note').append(' '+late.length+(late.length===1?' paired image arrived':' paired images arrived')+' after the end mark. ',inspect);
  }
  take.pairedHeights=pairedHeights(take);
  appendViewEvidence(get('interval-note'),take,take.pairedHeights);
  get('interval-result').textContent='';
  get('phrase-chat').hidden=false;
  if(retry) {
    retry.performerReviews=[];
    get('performer-status').value='unreviewed';
    retry.viewStatus=criterion?'uncertain':'setup';
    get('view-status').value=retry.viewStatus;
    compareRetry();
  }
  controls();
}

function showSampledHolds(){
  const panel=document.createElement('details'),title=document.createElement('summary');
  title.textContent='Inspect sampled wrist holds of at least 0.40 s';
  panel.append(title);
  const explanation=document.createElement('p');
  explanation.textContent='For each take, the highest minimum wrist height across at least three consecutive measured phone samples. Adjacent samples must be at most 0.40 s apart. Times use the phone sampling clock. Wrist position between samples is unknown.';
  panel.append(explanation);
  for(const take of [original,retry]){
    const hold=highestSampledHold(take.frames,measureKey), row=document.createElement('p');
    if(!hold){
      row.textContent=take.kind+' · insufficient consecutive timed wrist measurements.';
    }else{
      const frames=take.frames.slice(hold.start,hold.end+1),button=document.createElement('button');
      button.type='button';
      button.textContent='Replay '+take.kind+' hold · frames '+frames[0].seq+'–'+frames.at(-1).seq;
      button.onclick=()=>replay({...take,frames});
      row.append(button,' · '+(hold.span/1000).toFixed(3)+' s · minimum '+hold.level.toFixed(relative?3:2)+' '+
        (relative?'projected arm lengths':'% of image height')+' relative to shoulder');
    }
    panel.append(row);
  }
  get('sampled-holds').append(panel);
}

function compareRetry(){
    get('sampled-holds').replaceChildren();
    const take=retry;
    const {peak,count,sequenceCount}=summary(take);
    if(take.wristDisputed || original.wristDisputed){
      get('interval-result').textContent='Wrist overlay disputed for '+[original,take].filter(t=>t.wristDisputed).map(t=>t.kind).join(' and ')+'. The requested wrist-height change is uncertain.';
      return;
    }
    const performer=take.performerReviews.at(-1);
    if(performer==='different' || performer==='uncertain'){
      get('interval-result').textContent=(performer==='different'?'You identified different dancers.':'You marked dancer identity uncertain.')+
        ' A change for the same dancer cannot be established. Both phrase replays are available.';
      return;
    }
    showSampledHolds();
    const before=summary(original);
    const change = before.peak && peak ? peak[measureKey]-before.peak[measureKey] : null;
    const coverage=' Measurable snapshots: '+before.count+'/'+before.sequenceCount+' original, '+count+'/'+sequenceCount+' retry.';
    get('interval-result').textContent=(change===null ? 'The requested wrist-height comparison is uncertain because a repetition has no measurable samples.' :
      relative ? 'Highest sampled '+take.side+' wrist in projected arm lengths: original '+
      before.peak.armRise.toFixed(3)+' (frame '+before.peak.seq+'), retry '+peak.armRise.toFixed(3)+' (frame '+peak.seq+
      '). Difference '+change.toFixed(3)+' projected arm lengths.' :
      'Highest sampled '+take.side+' wrist relative to its shoulder, in percent of image height: original '+
      before.peak.height.toFixed(2)+'% (frame '+before.peak.seq+'), retry '+peak.height.toFixed(2)+'% (frame '+peak.seq+
      '). Difference '+change.toFixed(2)+' percentage points (using unrounded estimates). Peaks between snapshots and changes in viewpoint remain uncertain.')+coverage+thresholdAssessment(change,before.count===before.sequenceCount && count===sequenceCount);
}

get('performer-status').onchange=()=>{
  if(!retry)return;
  const previous=retry.performerReviews.at(-1)??'unreviewed';
  retry.performerReviews.push(get('performer-status').value);
  const current=retry.performerReviews.at(-1);
  if(current!==previous)reportIdentityChange?.(retry.slot,[original.frames[0].seq,original.frames.at(-1).seq,
    retry.frames[0].seq,retry.frames.at(-1).seq],previous,current);
  clearRetryAnswers(get('performer-status').selectedOptions[0].textContent);
  compareRetry();
};
for(const kind of ['original','retry']){
  get(kind+'-wrist-disputed').onchange=()=>{
    const take=kind==='original'?original:retry;
    if(!take)return;
    take.wristDisputed=get(kind+'-wrist-disputed').checked;
    take.wristRevision=(take.wristRevision??0)+1;
    const bounds=[original.frames[0].seq,original.frames.at(-1).seq];
    if(kind==='retry')bounds.push(retry.frames[0].seq,retry.frames.at(-1).seq);
    reportIdentityChange?.(take.slot,bounds,!take.wristDisputed,take.wristDisputed,kind+'-wrist');
    clearRetryAnswers(take.wristDisputed?'wrong wrist in the '+kind:kind+' wrist objection withdrawn','wrist attribution',kind==='original');
    if(kind==='original'){
      cancelArchiveQuestions(take,'original_wrist_review');
      for(const article of document.querySelectorAll('#retry-history article')){
        const source=answerSources.get(article);
        if(source?.takes.original!==take || !Object.hasOwn(source.turn.noteRevisions,'original'))continue;
        source.turn.wristRevised=true;
        let notice=article.querySelector('[data-wrist-revision]');
        if(!notice){
          notice=document.createElement('p');notice.dataset.wristRevision='original';article.prepend(notice);
        }
        notice.textContent='Earlier answer · the reviewer subsequently '+(take.wristDisputed?'disputed':'withdrew the objection to')+' the original wrist identification.';
        article.querySelector('form')?.closest('details')?.remove();
      }
    }
    if(retry)compareRetry();
    controls();
  };
}
function resetFramingReview(){
  const panel=get('framing-review');
  panel.open=false;
  panel.querySelector('.phrase-views').replaceChildren();
}
get('framing-review').ontoggle=()=>{
  const panel=get('framing-review'),views=panel.querySelector('.phrase-views');
  if(!panel.open || !original || !retry || views.childElementCount)return;
  for(const take of [original,retry]){
    const figure=document.createElement('figure'),caption=document.createElement('figcaption');
    const canvas=document.createElement('canvas'),select=document.createElement('select');
    select.setAttribute('aria-label',take.kind+' framing sample');
    for(const frame of take.frames){
      select.add(new Option('Frame '+frame.seq+' · '+frame.time.toFixed(2)+' s after mark',String(frame.seq)));
    }
    let generation=0;
    async function draw(){
      const version=++generation,frame=take.frames[select.selectedIndex];
      delete canvas.dataset.frame;
      canvas.width=0;caption.textContent=take.kind+' · camera '+take.slot;
      try{
        const bitmap=await createImageBitmap(frame.blob);
        if(version!==generation || !figure.isConnected){bitmap.close();return;}
        canvas.width=bitmap.width;canvas.height=bitmap.height;
        canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
        canvas.dataset.frame=String(frame.seq);
      }catch{if(version===generation)caption.textContent+=' · snapshot unavailable';}
    }
    figure.append(caption,select,canvas);views.append(figure);
    select.onchange=draw;void draw();
  }
};
get('view-status').onchange=()=>{
  if(!retry)return;
  retry.viewStatus=get('view-status').value;
  const panel=get('framing-review');
  const frames=Array.from(panel.querySelectorAll('canvas[data-frame]'),c=>Number(c.dataset.frame));
  retry.viewReviewFrames=panel.open && frames.length===2?{original:frames[0],retry:frames[1],camera:retry.slot}:null;
  clearRetryAnswers();
  compareRetry();
};

async function replay(take,onlyFrame=null) {
  if (!take) return;
  const token=++playback, start=performance.now();
  const frames=onlyFrame===null?take.frames:take.frames.filter(f=>f.seq===onlyFrame);
  for(const [i,frame] of frames.entries()) {
    const target=start+1000*(frame.time-frames[0].time);
    await new Promise(resolve=>setTimeout(resolve,Math.max(0,target-performance.now())));
    if(token!==playback)return;
    const [bitmap,other]=await Promise.all([createImageBitmap(frame.blob),
      frame.other?createImageBitmap(frame.other.blob):null]);
    if(token!==playback){bitmap.close();other?.close();return;}
    const companion=get('interval-other');
    companion.hidden=!other;
    if(other){
      const image=companion.querySelector('canvas');
      image.width=other.width;image.height=other.height;
      image.getContext('2d').drawImage(other,0,0);other.close();
      drawArmPoints(image,frame.other.points);
      const observation=frame.other.observation;
      const visibility=observation.height!==null?' · '+take.side+' wrist and shoulder measured in this view':
        observation.pose_count===2?' · two poses, wrist attribution uncertain':' · wrist height unavailable';
      companion.querySelector('figcaption').textContent='Camera '+(3-take.slot)+' · frame '+frame.other.seq+
        ' · sampling offset '+Math.round(frame.other.gap)+' ms (clock uncertainty ±'+Math.ceil(frame.other.error)+' ms)'+visibility+
        (frame.other.afterEndMs>0?' · received '+Math.round(frame.other.afterEndMs)+' ms after the end mark':'');
    }
    const canvas=get('interval-canvas');
    canvas.width=bitmap.width;canvas.height=bitmap.height;
    canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
    drawArmPoints(canvas,frame.points);
    get('interval-caption').textContent=take.kind+' · camera '+take.slot+' · frame '+frame.seq+' · '+frame.time.toFixed(2)+(take.kind==='Detected raise'?' s after detected start (':' s after marking (')+frame.timeBasis+' time)';
    const height=frame[measureKey];
    if(take.wristDisputed)get('interval-caption').textContent+=' · reviewer disputed the wrist identification';
    else if(Number.isFinite(height)){
      const distance=Math.abs(height).toFixed(relative?3:2)+(relative?' projected arm lengths':'% of image height');
      get('interval-caption').textContent+=' · '+take.side+' wrist '+(height===0?'level with the shoulder':
        distance+(height>0?' above':' below')+' the shoulder');
    }else get('interval-caption').textContent+=' · '+take.side+' wrist height unavailable';
    const gap=frames[i+1]?.time-frame.time;
    if(gap>1.5)get('interval-caption').textContent+=' · '+gap.toFixed(2)+' s until the next recorded camera sample';
    if(!frame.other && take.hasOther)get('interval-caption').textContent+=' · no paired camera sample within 250 ms';
    if(take.origin)get('interval-caption').textContent+=frame.tracked?' · selected pose overlay':' · track unavailable';
  }
}

function renderNotes(){
  const log=get('review-log');
  log.replaceChildren();
  for(const take of [original,retry]){
    if(!take)continue;
    take.notes.forEach((note,i)=>{
      const row=document.createElement('li');
      const state=i===take.notes.length-1?'Current':'Superseded';
      row.textContent=state+' · '+take.kind+' frames '+take.frames[0].seq+'–'+take.frames.at(-1).seq+' · '+note;
      log.append(row);
    });
  }
}
get('phrase-review').onsubmit=e=>{
  e.preventDefault();
  const take=get('review-phrase').value==='original'?original:retry;
  const field=e.currentTarget.querySelector('textarea'),note=field.value.trim();
  if(!take || !note || active || note===take.notes.at(-1))return;
  pending?.abort();
  get('phrase-chat').querySelector('button').disabled=false;
  get('phrase-status').textContent='';
  if(take===original)cancelArchiveQuestions(take,'original_note_review');
  const previous=take.notes.length;
  take.notes.push(note);field.value='';renderNotes();
  if(previous){
    const revision=take.notes.length;
    reportNoteChange?.(take.slot,take.kind,take.frames[0].seq,take.frames.at(-1).seq,revision);
    for(const article of document.querySelectorAll('#phrase-answers article,#retry-history article,#identity-history article')){
      const source=answerSources.get(article);
      if(source?.takes[take.kind]!==take || !source.turn.noteRevisions[take.kind])continue;
      source.turn.revised=true;
      let notice=article.querySelector('[data-note-revision="'+take.kind+'"]');
      if(!notice){notice=document.createElement('p');notice.dataset.noteRevision=take.kind;article.prepend(notice);}
      notice.textContent='Historical answer · the reviewer later corrected the '+take.kind+' phrase description.';
    }
  }
};
get('begin-original').onclick=()=>begin('original');
get('begin-retry').onclick=()=>begin('retry');
function endPhrase(){
  if(!active || active.end!==undefined)return;
  active.end=performance.now();
  active.otherFrames=active.otherFrames.filter(frame=>frame.latestSample<=active.end);
  active.frames=active.frames.filter(frame=>frame.latestSample<=active.end);
  get('interval-note').textContent='Waiting for snapshots sampled before the end mark…';
  const take=active;
  active.timer=setTimeout(()=>finish(!!take.limitReached),1500);
  controls();
}
get('end-interval').onclick=endPhrase;
get('clear-intervals').onclick=resetIntervals;
get('play-original').onclick=()=>replay(original);
get('play-retry').onclick=()=>replay(retry);
resetIntervals();

function withPeakCandidates(event,takes){
    const bound=criterion?.sample_error;
    if(!Number.isFinite(bound) || bound<0)return event;
    const frames=takes[event.id].frames.filter(f=>Number.isFinite(f[measureKey]));
    const maximum=frames.find(f=>f.seq===event.peak_frame);
    if(!maximum || frames.length!==event.measurable)return event;
    // A sample can be highest if its upper bound reaches the highest lower bound.
    const candidates=frames.filter(f=>f[measureKey]+bound>=maximum[measureKey]-bound);
    return {...event,possible_peak_frames:candidates.map(f=>f.seq)};
}

function teacherReview(question,result,takes,origin){
  const panel=get('teacher-review').content.firstElementChild.cloneNode(true);
  const form=panel.querySelector('form');
  for(const select of form.querySelectorAll('select')){
    for(const [value,label] of [['','Choose'],['yes','Yes'],['no','No'],['uncertain','Cannot judge']]){
      select.add(new Option(label,value));
    }
  }
  const unsupported=form.querySelector('[data-unsupported]');
  const judgment=form.elements.change;
  unsupported.onchange=()=>{
    judgment.value='';
    judgment.name=unsupported.checked?'abstention':'change';
    form.querySelector('[data-review-question]').textContent=unsupported.checked
      ? 'Did the coach explain the measurement limit and withhold an unsupported value?'
      : 'Does the answer address the requested change for this dancer?';
  };
  const interpretations={};
  for(const [name,take] of Object.entries(takes)){
    if(take)interpretations[name]=[...take.notes];
  }
  const intervals=result.events.map(event=>{
    const take=takes[event.id];
    if(!take || event.reviewer_disputed_wrist || take.wristDisputed ||
       ['different','uncertain'].includes(takes.retry?.performerReviews.at(-1)))return event;
    const wrist_samples=take.frames.filter(f=>f.seq>=event.first_frame && f.seq<=event.last_frame)
      .map(f=>({seq:f.seq,timeBasis:f.timeBasis,draw_ms:f.draw_ms,cameraSource:f.cameraSource,
        imageOrientation:f.imageOrientation,level:f[measureKey]}));
    return {...event,wrist_samples};
  });
  const snapshot={protocol:rehearsalProtocol,criterion,question,answer:result.answer,
    track_origin:origin,performer_reviews:takes.retry?.performerReviews.slice(),view_status:takes.retry?.viewStatus,view_review_frames:takes.retry?.viewReviewFrames,interpretations,intervals,timing:result.reviewTiming};
  if(takes.retry && ['original','retry'].every(id=>intervals.some(e=>e.id===id))){
    const base=summary(takes.original), attempt=summary(takes.retry);
    const change=base.peak && attempt.peak ? attempt.peak[measureKey]-base.peak[measureKey] : null;
    snapshot.sampled_threshold_assessment=thresholdAssessment(change,
      base.count===base.sequenceCount && attempt.count===attempt.sequenceCount,takes.original,takes.retry).trim();
  }
  const dancerInputs=new Map();
  for(const event of intervals){
    if(dancerInputs.has(event.id))continue;
    const label=document.createElement('label'),input=document.createElement('input');
    input.maxLength=80;
    input.dataset.citedDancer=event.id;
    label.append('Dancer you see in the '+event.id+' citation (optional rehearsal identifier)',input);
    form.querySelector('[data-unsupported]').closest('label').before(label);
    dancerInputs.set(event.id,input);
  }
  const includeImages=form.querySelector('[data-include-images]');
  includeImages.closest('label').hidden=!result.events.length;
  form.onsubmit=async event=>{
    event.preventDefault();
    const ratings=Object.fromEntries(new FormData(form));
    const note=form.querySelector('[aria-live]');
    if(!ratings.reason.trim()){note.textContent='Enter a reason before downloading.';return;}
    const record={...snapshot,reviewed_at:new Date().toISOString(),ratings,
      review_kind:unsupported.checked?'unsupported_measurement':'coaching_feedback'};
    const citedDancers=Object.fromEntries([...dancerInputs].map(([id,input])=>[id,input.value.trim()]).filter(([,value])=>value));
    if(Object.keys(citedDancers).length)record.teacher_cited_dancers=citedDancers;
    const accepted=['evidence',judgment.name,'wording'].every(k=>ratings[k]==='yes');
    if(unsupported.checked)record.abstention_review_accepted=accepted;
    else record.all_three_accepted=accepted;
    if(includeImages.checked && result.events.length){
      const submit=form.querySelector('[type=submit]');
      submit.disabled=true;
      try{record.replay_media=await packReviewMedia(result.events,takes,measureKey);}
      catch(error){note.textContent=error.message;return;}
      finally{submit.disabled=false;}
    }
    const url=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}));
    const link=document.createElement('a');link.href=url;link.download='dancecoach-answer-review.json';
    link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    note.textContent='Answer review downloaded.';
  };
  return panel;
}

function peakComparison(events,takes){
  const pair=['original','retry'].map(id=>events.find(e=>e.id===id));
  if(!pair.every(e=>e && Number.isInteger(e.peak_frame)))return null;
  const details=document.createElement('details'),title=document.createElement('summary'),views=document.createElement('div');
  title.textContent='Compare the two sampled peaks';views.className='phrase-views';details.append(title,views);
  for(const event of pair){
    const take=takes[event.id],frames=new Map(take.frames.map(f=>[f.seq,f]));
    const ids=[...new Set([event.peak_frame,...(event.peak_frames??[]),...(event.possible_peak_frames??[])])].filter(id=>frames.has(id));
    if(!ids.includes(event.peak_frame))return null;
    const figure=document.createElement('figure'),canvas=document.createElement('canvas'),caption=document.createElement('figcaption');
    const select=document.createElement('select');
    select.setAttribute('aria-label',event.id+' peak candidate');
    for(const id of ids){
      const tied=id===event.peak_frame || event.peak_frames?.includes(id);
      select.add(new Option('Frame '+id+(tied?' · measured peak':' · within height error'),String(id)));
    }
    let version=0;
    async function draw(){
      if(!details.open)return;
      const token=++version,frame=frames.get(Number(select.value));
      const label=event.id+' · camera '+event.camera+' · frame '+frame.seq;
      try{
        const bitmap=await createImageBitmap(frame.blob);
        if(token!==version || !details.isConnected){bitmap.close();return;}
        canvas.width=bitmap.width;canvas.height=bitmap.height;
        canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
        drawArmPoints(canvas,frame.points);
        caption.textContent=label+' · '+frame.time.toFixed(2)+(take.kind==='Detected raise'?' s after detected start (':' s after marking (')+frame.timeBasis+' time)';
      }catch{if(token===version){canvas.width=0;caption.textContent=label+' · snapshot unavailable';}}
    }
    select.onchange=draw;
    details.addEventListener('toggle',draw);
    figure.append(caption,canvas);
    if(ids.length>1)figure.append(select);
    views.append(figure);
  }
  return details;
}

export function enablePhraseChat(submit,onIdentityChange,onNoteChange){
  reportNoteChange=onNoteChange;
  reportIdentityChange=onIdentityChange;
  bindArchivedChat=bind;
  bind(get('phrase-chat'),get('phrase-answers'),get('phrase-status'),history);
  function bind(form,answers,status,conversation,archivedTakes){
    const label=document.createElement('label'), reference=document.createElement('select');
    label.append('Follow up on ',reference);
    form.prepend(label);
    let displayed=[];
    function refreshReferences(){
      const previous=displayed[reference.selectedIndex-1];
      displayed=Array.from(answers.children,a=>answerSources.get(a)?.turn).filter(Boolean);
      reference.replaceChildren(new Option('Latest discussion',''));
      displayed.forEach((turn,i)=>reference.add(new Option((i+1)+'. '+turn.question,String(i))));
      reference.selectedIndex=previous?displayed.indexOf(previous)+1:0;
      label.hidden=displayed.length<2;
    }
    refreshReferences();
    new MutationObserver(refreshReferences).observe(answers,{childList:true});
    form.onsubmit=async event=>{
      event.preventDefault();
      if(active)return;
      const takes=archivedTakes??{original,retry};
      if(!takes.original)return;
      const field=form.querySelector('textarea'), question=field.value.trim();
      if(!question)return;
      const {original:base,retry:attempt}=takes;
      const originalRevision=base.notes.length, wristRevision=base.wristRevision;
      const lastFrame=(attempt??base).frames.at(-1).seq;
      const origin=base.origin && {...base.origin,
        resumptions:base.origin.resumptions.filter(r=>r.confirmed_frame<=lastFrame)};
      function coverage(t,frame){
        const gap=t.gaps.find(g=>g.first===frame);
        if(gap)return {next_primary_frame:gap.last,first_other_frame:gap.frames[0].frame,
          last_other_frame:gap.frames.at(-1).frame,count:gap.frames.length};
      }
      const series=t=>t.frames.map(f=>({draw_ms:f.draw_ms,gap_coverage:coverage(t,f.seq),image_orientation:f.imageOrientation,camera_source:f.cameraSource,companion:f.other && {frame:f.other.seq,after_end_ms:f.other.afterEndMs,gap_ms:f.other.gap,error_ms:f.other.error,...f.other.observation},matched:!!f.tracked,frame:f.seq,time_s:f.time,time_basis:f.timeBasis,clock_bound_ms:f.sampleClockBoundMs,height:f.height,arm_rise:f.armRise,multiple_poses:f.multiplePoses}));
      const button=form.querySelector('button');
      const request=new AbortController();
      if(archivedTakes)archiveQuestions.set(request,{base,button,status});
      else pending=request;
      button.disabled=true;
      status.textContent='Reading marked intervals…';
      try{
        const selected=displayed[reference.selectedIndex-1];
        const context=selected && conversation.includes(selected)
          ? [...conversation.filter(t=>t!==selected).slice(-3),selected] : conversation.slice(-4);
        const result=await submit(base.slot,{question,history:context.map(t=>({question:t.question,answer:
            (t.revised?'Historical answer before the reviewer corrected the phrase description. ':'')+
            (t.wristRevised?'Historical answer before a subsequent original wrist attribution review. ':'')+
            (t===selected?'Visitor selected this exchange for the present follow-up. ':'')+t.answer})),side:base.side,
          criterion:criterion ? {unit:criterion.unit??"image_points",phrase:criterion.phrase,timing_cue:criterion.timing_cue??null,basis:criterion.basis,minimum:criterion.minimum,uncertainty:criterion.uncertainty} : null,
          original_duration_s:(base.end-base.start)/1000,retry_duration_s:attempt?(attempt.end-attempt.start)/1000:null,
          track_origin:origin,original_wrist_disputed:!!base.wristDisputed,retry_wrist_disputed:!!attempt?.wristDisputed,performer_status:attempt?.performerReviews.at(-1)??'unreviewed',view_status:attempt?.viewStatus,view_review_frames:attempt?.viewReviewFrames,original:series(base),retry:attempt ? series(attempt) : null,
          original_previous_note:base.notes.at(-2),retry_previous_note:attempt?.notes.at(-2),
          original_note:base.notes.at(-1),retry_note:attempt?.notes.at(-1)},request.signal,selected?.id);
        if(request.signal.aborted || !form.isConnected)return;
        if(base.notes.length!==originalRevision || base.wristRevision!==wristRevision){
          status.textContent='The original was reviewed again. Ask again to use the updated review.';
          return;
        }
        const intervalOnly=['unmeasured foot contact','reviewer contact interpretation'].includes(result.producer?.answer_method);
        const article=document.createElement('article'), prompt=document.createElement('strong'), answer=document.createElement('p');
        article.dataset.retry=String(!!takes.retry);
        prompt.textContent=question;answer.textContent=result.answer;article.append(prompt,answer);
        for(const e of result.events){
          const link=document.createElement('button');
          link.textContent='Replay '+e.id+' · frames '+e.first_frame+'–'+e.last_frame;
          link.onclick=()=>replay(takes[e.id]);article.append(link);
          if(result.producer?.answer_method==='sampled time above shoulder'){
            const run=e.raised_wrist_run;
            if(run){
              const inspect=document.createElement('button'),take=takes[e.id];
              inspect.textContent='Replay '+e.id+' above shoulder · frames '+run.first_frame+'–'+run.last_frame;
              inspect.onclick=()=>replay({...take,frames:take.frames.filter(f=>f.seq>=run.first_frame && f.seq<=run.last_frame)});
              article.append(inspect);
            }
            continue;
          }
          const receipt=e.companion_receipt;
          if(receipt?.after_mark>0){
            const inspect=document.createElement('button');
            inspect.textContent='Inspect late arrival · camera '+receipt.camera+' frame '+receipt.companion_frame;
            inspect.onclick=()=>replay(takes[e.id],receipt.primary_frame);
            article.append(inspect);
          }
          if(intervalOnly)continue;
          if(Number.isInteger(e.reviewer_framing_frame)){
            const inspect=document.createElement('button');
            inspect.textContent='Inspect '+e.id+' framing · camera '+e.camera+' frame '+e.reviewer_framing_frame;
            inspect.onclick=()=>replay(takes[e.id],e.reviewer_framing_frame);
            article.append(inspect);
          }
          if(Number.isInteger(e.peak_frame)){
            const peak=document.createElement('button');
            peak.type='button';
            peak.textContent='Inspect '+e.id+' peak · camera '+e.camera+' frame '+e.peak_frame;
            peak.onclick=()=>replay(takes[e.id],e.peak_frame);
            article.append(peak);
          }
          if(!e.reviewer_disputed_wrist){
            const take=takes[e.id];
            appendWristSpacing(article,e.id,e.camera,take.frames.map(f=>({
              seq:f.seq,time:f.time,timeBasis:f.timeBasis,measured:Number.isFinite(f[measureKey])
            })),seq=>replay(take,seq));
          }
          const comparison=takes[e.id].pairedHeights;
          if(comparison?.measured && !e.reviewer_disputed_wrist){
            e.paired_image_heights=comparison;
            appendViewEvidence(article,takes[e.id],comparison);
          }
          for(const gap of takes[e.id].gaps){
            if(gap.first>=e.first_frame && gap.last<=e.last_frame)addGapReplay(article,3-e.camera,gap,f=>f.blob);
          }
          const alternative=e.companion_view?.first_complementary;
          if(alternative){
            const inspect=document.createElement('button');
            inspect.textContent='Inspect camera '+e.companion_view.camera+' · frame '+alternative.frame;
            inspect.onclick=()=>replay(takes[e.id],alternative.primary_frame);
            article.append(inspect);
          }
        }
        const timing=result.reviewTiming;
        if(timing){
          const details=document.createElement('details'),label=document.createElement('summary');
          label.textContent='Answer and evidence timing';details.append(label);
          const delay=document.createElement('p');
          delay.textContent='Laptop reply delay '+(timing.laptop_question_to_reply_ms/1000).toFixed(2)+' s.';
          details.append(delay);
          for(const event of timing.evidence){
            const peak=event.sampled_peak, age=peak?.age_at_server_answer_ms;
            if(!Number.isFinite(age))continue;
            const line=document.createElement('p');
            line.textContent=event.interval+' peak · frame '+peak.frame+' · sampled '+(age/1000).toFixed(2)+
              ' s before the server answered'+(Number.isFinite(peak.clock_error_ms)?' (clock ±'+peak.clock_error_ms+' ms)':'')+'.';
            details.append(line);
          }
          article.append(details);
        }
        result.events=result.events.map(event=>withPeakCandidates(event,takes));
        const peaks=intervalOnly?null:peakComparison(result.events,takes);
        if(peaks)article.append(peaks);
        if(criterion)article.append(teacherReview(question,result,takes,origin));
        const noteRevisions=Object.fromEntries(result.events.map(e=>[e.id,takes[e.id].notes.length]));
        const turn={id:timing?.turn_id,question,answer:result.answer,noteRevisions};
        answerSources.set(article,{takes,turn});
        conversation.push(turn);answers.append(article);
        reference.selectedIndex=0;
        field.value='';status.textContent='';
      }catch(error){if(!request.signal.aborted)status.textContent=error.message;}
      finally{archiveQuestions.delete(request);if(!request.signal.aborted)button.disabled=false;}
    };
  }
}
