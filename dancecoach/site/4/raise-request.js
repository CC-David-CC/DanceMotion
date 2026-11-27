// A tab retains the requested change. Every question reads both sets of measurements
// again, using the owner's cookie or the review grant scoped to each recording.
const get = id => document.getElementById(id);
const key = 'dancecoach.raise-request.v1';
const path = id => '/dancecoach/private/takes/'+encodeURIComponent(id);
let take, report, goal, pending;
let history = [];
try { goal = JSON.parse(sessionStorage.getItem(key)); } catch { goal = null; }

if(goal && (!/^[a-f0-9]{32}$/.test(goal.take) || !['left','right'].includes(goal.side) ||
   !['higher','lower'].includes(goal.direction) || !Number.isFinite(goal.minimum) || goal.minimum<=0 ||
   !Number.isInteger(goal.repetition) || goal.id!==goal.side+'-raise-'+goal.repetition))goal=null;

function validEvents(data) {
  return data && data.version>=5 && data.ambiguous_samples===0 && Array.isArray(data.events) ? data.events : [];
}
function describe(event) {
  return event.side+' raise '+event.repetition+' · '+event.start_s.toFixed(2)+'–'+event.end_s.toFixed(2)+' s';
}
function goalText() {
  const unit=goal.minimum===1?'percentage point':'percentage points';
  return 'Bring the '+goal.side+' wrist peak at least '+goal.minimum+' '+unit+' of image height '+
    goal.direction+' relative to its shoulder than in original raise '+goal.repetition+'.';
}
function resetAnswers() {
  pending?.abort(); pending=null;
  history=[];
  for(const video of get('raise-answers').querySelectorAll('video')){
    video.pause();video.removeAttribute('src');video.load();
  }
  get('raise-answers').replaceChildren();
  get('raise-question').querySelector('button').disabled=false;
  get('raise-message').textContent='';
}
function loadChoices() {
  resetAnswers();
  const events=validEvents(report);
  const options=(items)=>items.map(e=>new Option(describe(e),e.id));
  get('baseline-raise').replaceChildren(...options(events));
  get('pin-raise').disabled=!events.length;
  get('raise-request').hidden=!take || (!events.length && !goal);
  get('raise-goal').textContent=goal ? goalText()+' Open the retry recording or its private review link in this tab.' : '';
  if(goal && take && goal.take!==take){
    const original=document.createElement('a');
    original.href='#'+new URLSearchParams({take:goal.take,review:'1'});
    original.textContent='Revisit the original to change the request';
    get('raise-goal').append(' ',original);
  }
  get('forget-raise').hidden=!goal;
  const choices=goal ? events.filter(e=>e.side===goal.side && (goal.take!==take || e.start_s>=goal.end_s && e.id!==goal.id)) : [];
  get('retry-raise').replaceChildren(...options(choices));
  get('check-raise').hidden=!choices.length;
  get('raise-comparable').checked=false;
  if(take && goal && !choices.length)get('raise-message').textContent='No eligible retry for this request in the selected recording.';
}
export function updateRaiseRequest(id,analysis) {
  take=id;report=analysis;loadChoices();
}
get('pin-raise').onclick=()=>{
  const minimum=get('raise-minimum');
  const event=validEvents(report).find(e=>e.id===get('baseline-raise').value);
  if(!event || !minimum.value || !minimum.reportValidity()){
    get('raise-message').textContent='Enter a positive minimum change in percentage points.';return;
  }
  goal={take,id:event.id,side:event.side,repetition:event.repetition,start_s:event.start_s,end_s:event.end_s,
    frame:event.frame,minimum:minimum.valueAsNumber,direction:get('raise-direction').value,
    version:report.version,model:report.model,sampling_hz:report.sampling_hz};
  loadChoices();
  try { sessionStorage.setItem(key,JSON.stringify(goal)); }
  catch { get('raise-message').textContent='Tab storage is unavailable. This request lasts until you leave the page.'; }
};
get('forget-raise').onclick=()=>{
  goal=null;try { sessionStorage.removeItem(key); } finally { loadChoices(); }
};
for(const id of ['retry-raise','raise-comparable']){
  get(id).onchange=()=>{resetAnswers();if(id==='retry-raise')get('raise-comparable').checked=false;};
}

async function read(url, signal, options={}) {
  const response=await fetch(url,{cache:'no-store',signal,...options});
  if(!response.ok)throw Error('This recording or its analysis is unavailable. Reopen an authorized review link for each take.');
  return response.json();
}
function intervalPlayer(label,id,event) {
  const figure=document.createElement('figure'),caption=document.createElement('figcaption');
  const button=document.createElement('button'),video=document.createElement('video');
  video.playsInline=true;video.controls=true;video.preload='none';
  caption.textContent=label+' · take '+id.slice(0,8)+' · '+describe(event);
  button.type='button';button.textContent='Replay '+label.toLowerCase();
  let stopAt=null;
  video.addEventListener('timeupdate',()=>{
    if(stopAt!==null && video.currentTime>=stopAt){
      video.pause();video.currentTime=stopAt;stopAt=null;
    }
  });
  button.onclick=async()=>{
    if(!video.src)video.src=path(id);
    video.currentTime=event.start_s;stopAt=event.end_s;
    try{await video.play();}catch{stopAt=null;caption.textContent='Playback unavailable · '+describe(event);}
  };
  figure.append(caption,button,video);
  return figure;
}
function assess(a,b,adjacent,confirmed,trendOnly) {
  if(!confirmed)return 'The comparison is uncertain until you confirm the dancer and camera setup in both intervals.';
  if(![a.peak_percent_image_height,b.peak_percent_image_height,a.shifted_peak_percent_image_height,
       b.shifted_peak_percent_image_height].every(Number.isFinite))return 'The comparison is uncertain because both sampling grids need a measured peak in each interval.';
  let main=b.peak_percent_image_height-a.peak_percent_image_height;
  let shifted=b.shifted_peak_percent_image_height-a.shifted_peak_percent_image_height;
  if(adjacent){
    main=b.difference_from_previous_same_side_percentage_points??main;
    shifted=b.shifted_difference_from_previous_percentage_points??shifted;
  }
  const sign=goal.direction==='higher'?1:-1;
  // Stored peak heights are rounded to 0.01 percentage points each.
  const deltas=[main*sign,shifted*sign];
  const verdict=Math.min(...deltas)-0.01>=goal.minimum?'Both sampling grids meet the requested change.':
    Math.max(...deltas)+0.01<goal.minimum?'Both sampling grids fall short of the requested change.':
    'Whether the sampled peaks meet the requested change is uncertain.';
  const signed=n=>(n>=0?'+':'')+n.toFixed(2);
  const trend=main>0.01 && shifted>0.01?'Both grids put the retry wrist higher.':
    main< -0.01 && shifted< -0.01?'Both grids put the retry wrist lower.':'The direction of the change is uncertain.';
  return (trendOnly?trend:verdict+' '+trend)+' Retry minus original was '+signed(main)+' percentage points of image height. Sampling 0.10 s later gave '+signed(shifted)+'.';
}
get('raise-question').onsubmit=async e=>{
  e.preventDefault();
  const field=e.target.querySelector('textarea'),question=field.value.trim();
  if(!goal || !question || pending)return;
  const retryId=get('retry-raise').value,confirmed=get('raise-comparable').checked;
  const run=new AbortController();pending=run;
  const signal=run.signal,button=e.target.querySelector('button');
  button.disabled=true;get('raise-message').textContent='Checking the selected intervals…';
  try{
    const intent=await read(path(take)+'/raise-question',signal,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question,side:goal.side,direction:goal.direction,history:history.slice(-4)})});
    const current=read(path(take)+'/raises',signal);
    const [first,later]=await Promise.all([goal.take===take?current:read(path(goal.take)+'/raises',signal),current]);
    signal.throwIfAborted();
    const a=validEvents(first).find(e=>e.id===goal.id && e.side===goal.side && e.start_s===goal.start_s && e.end_s===goal.end_s && e.frame===goal.frame);
    const b=validEvents(later).find(e=>e.id===retryId && e.side===goal.side);
    if(!a || !b || [first,later].some(r=>r.model!==goal.model || r.version!==goal.version || r.sampling_hz!==goal.sampling_hz) ||
       (goal.take===take && (a.id===b.id || b.start_s<a.end_s)))throw Error('The selected raises or their analysis changed. Select the original and retry again.');
    const topic=intent.intent;
    const comparison=['assess','trend'].includes(topic);
    const answer=comparison?goalText()+' '+assess(a,b,goal.take===take && b.repetition===a.repetition+1,confirmed,topic==='trend'):
      topic==='other_side'?'The saved request is for the '+goal.side+' wrist. Select an original raise for the other wrist to change the request.':
      topic==='goal'?goalText():topic==='original'?'Original · '+describe(a):topic==='retry'?'Retry · '+describe(b):
      topic==='both'?'Replay the two selected intervals below.':'This comparison can check the requested wrist height in image coordinates and replay either interval.';
    const article=document.createElement('article'),prompt=document.createElement('strong'),body=document.createElement('p');
    prompt.textContent=question;body.textContent=answer;article.append(prompt,body);
    if(['original','both','assess','trend','goal'].includes(topic))article.append(intervalPlayer('Original',goal.take,a));
    if(['retry','both','assess','trend'].includes(topic))article.append(intervalPlayer('Retry',take,b));
    get('raise-answers').append(article);history.push({question,answer});
    field.value='';get('raise-message').textContent='';
  }catch(error){
    if(!signal.aborted){resetAnswers();get('raise-message').textContent=error.message;}
  }finally{if(pending===run){pending=null;button.disabled=false;}}
};
