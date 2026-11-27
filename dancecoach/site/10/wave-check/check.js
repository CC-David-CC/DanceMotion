const clip=document.getElementById('clip'),video=document.getElementById('video');
const summary=document.getElementById('summary'),sweeps=document.getElementById('sweeps');
let playback=0;
function inspect(start,end=start){
  const run=++playback;
  video.pause();video.currentTime=start;
  if(end<=start)return;
  video.play().then(()=>{
    function tick(){
      if(run!==playback || video.paused)return;
      if(video.currentTime>=end){video.pause();video.currentTime=end;return;}
      requestAnimationFrame(tick);
    }
    tick();
  }).catch(()=>{});
}
async function load(){
  playback++;
  document.getElementById("mark-cue").disabled=true;
  const name=clip.value;
  sweeps.replaceChildren();
  video.src=name==='wave'?'../wave-420-two-views-50hz.mp4':'raise.mp4';
  summary.textContent='Loading tracker results…';
  try{
    const response=await fetch('supported-'+name+'-events.json');
    if(!response.ok)throw Error();
    const record=await response.json();
    if(name!==clip.value)return;
    summary.textContent='Tracker count · '+record.complete_cycles+' complete waves.';
    const frames=record.intervals.flatMap(i=>i.excursion_frames);
    for(const [index,frame] of frames.entries()){
      const button=document.createElement('button');
      button.textContent='Sweep '+(index+1)+' · '+(frame/50).toFixed(2)+' s';
      button.onclick=()=>inspect(frame/50);
      sweeps.append(button);
    }
  }catch{if(name===clip.value)summary.textContent='The tracker results could not be loaded.';}
}
clip.onchange=load;
load();

const form=document.getElementById('chat'),answers=document.getElementById('answers'),status=document.getElementById('chat-status');
const memoryKey=name=>'dancecoach.wave-review.v1.'+name;
let turns=[],pending;
const mark=document.getElementById('mark-cue'),clear=document.getElementById('clear-cue');
const cueKey=()=>memoryKey(clip.value)+'.count-two';
function cue(){
  const raw=sessionStorage.getItem(cueKey());
  return raw===null?null:Number(raw);
}
function displayCue(){
  const value=cue();
  document.getElementById('cue-status').textContent=value===null?'Count two is unmarked.':'Count two marked at '+value.toFixed(2)+' s.';
  clear.hidden=value===null;
}
video.addEventListener('loadedmetadata',()=>{mark.disabled=false;});
function changeCue(value){
  pending?.abort();
  form.querySelector('button').disabled=false;
  status.textContent='';
  if(value===null)sessionStorage.removeItem(cueKey());
  else sessionStorage.setItem(cueKey(),String(value));
  displayCue();
}
mark.onclick=()=>{++playback;video.pause();changeCue(video.currentTime);};
clear.onclick=()=>changeCue(null);
function show(turn){
  const article=document.createElement('article'),prompt=document.createElement('strong'),answer=document.createElement('p');
  prompt.textContent=turn.question;answer.textContent=turn.answer;
  article.append(prompt,answer);
  for(const event of turn.events){
    const button=document.createElement('button');
    button.textContent=event.label+' · '+event.start_s.toFixed(2)+(event.start_s===event.end_s?'':'–'+event.end_s.toFixed(2))+' s';
    button.onclick=()=>inspect(event.start_s,event.end_s);
    article.append(button);
  }
  answers.append(article);
}
function restore(){
  pending?.abort();form.reset();form.querySelector('button').disabled=false;
  answers.replaceChildren();status.textContent='';
  turns=JSON.parse(sessionStorage.getItem(memoryKey(clip.value))||'[]');
  turns.forEach(show);displayCue();
}
clip.addEventListener('change',restore);
restore();
form.onsubmit=async event=>{
  event.preventDefault();
  const name=clip.value,question=form.querySelector('textarea').value.trim();
  if(!question)return;
  const request=new AbortController();pending=request;
  form.querySelector('button').disabled=true;status.textContent='Reading the measured sweeps…';
  try{
    const response=await fetch('../../wave-chat',{method:'POST',signal:request.signal,headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question,clip:name,count_two_s:cue(),history:turns.slice(-4).map(({question,answer})=>({question,answer}))})});
    if(!response.ok)throw Error();
    const turn={question,...await response.json()};
    if(request.signal.aborted)return;
    turns.push(turn);show(turn);form.reset();status.textContent='';
    sessionStorage.setItem(memoryKey(name),JSON.stringify(turns));
  }catch{if(!request.signal.aborted)status.textContent='The coach could not answer. Please retry.';}
  finally{if(!request.signal.aborted)form.querySelector('button').disabled=false;}
};
