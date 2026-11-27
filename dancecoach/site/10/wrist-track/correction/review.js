const el = id => document.getElementById(id);
const views = ['front','oblique'];
let frames, images, index = 0, timer = null;
const choices = new Map();
const draftKey = 'dancecoach.wrist-correction.speckled-wave.v1';

let turns = [], asking = false;
const selectionVersion = () => JSON.stringify([...choices].sort((a,b)=>a[0]-b[0]));

function draw() {
  el('ask').disabled=asking || !choices.size;
  const f = frames[index], assigned = new Map();
  for (const frame of frames) {
    if (choices.has(frame.tick)) assigned.set(frame.tick,choices.get(frame.tick));
    else if (assigned.has(frame.previous_tick)) assigned.set(frame.tick,assigned.get(frame.previous_tick)^frame.flip);
  }
  const next=frames.findIndex((frame,i)=>i>index && frame.uv && !assigned.has(frame.tick));
  el('next-review').disabled=next<0;
  el('next-review').onclick=()=>{if(next>=0){stop();index=next;draw();}};
  const right = assigned.get(f.tick);
  for (const view of views) {
    const ctx = el(view).getContext('2d');
    ctx.drawImage(images[index][view],0,0);
    for (const [i,[x,y]] of (f.uv?.[view] || []).entries()) {
      ctx.strokeStyle = ctx.fillStyle = i===right?'#00ff88':'#fce54e';
      ctx.lineWidth=2;
      ctx.beginPath(); ctx.arc(x,y,7,0,2*Math.PI); ctx.stroke();
      ctx.font='bold 16px sans-serif'; ctx.fillText(i===0?'A':'B',x+9,y-4);
    }
  }
  el('time').value=index;
  el('a').disabled=el('b').disabled=!f.uv;
  const state = right!==undefined ? (choices.has(f.tick)?'Your identification':'Following your identification')
    : f.uv?'Select a wrist to identify it here':f.status==='missing pair'?'Both wrists could not be matched':'The camera estimates disagree';
  el('status').textContent=f.time_s.toFixed(2)+' s · '+state+'.';
}
function stop() { clearInterval(timer); timer=null; el('play').textContent='Play'; }
function labelPastAnswers() {
  for(const note of el('answers').querySelectorAll('[data-version]')){
    note.textContent=note.dataset.version===selectionVersion()?'':'Answered with an earlier wrist selection.';
  }
}
function choose(i) { stop(); el("chat-status").textContent=""; choices.set(frames[index].tick,i);
  try { sessionStorage.setItem(draftKey,JSON.stringify([...choices])); } catch {}
  labelPastAnswers();draw(); }
el('a').onclick=()=>choose(0);
el('b').onclick=()=>choose(1);
for(const view of views) el(view).onclick=e=>{
  const uv=frames?.[index].uv?.[view];
  if(!uv) return;
  const rect=el(view).getBoundingClientRect();
  const distances=uv.map(([x,y])=>Math.hypot((e.clientX-rect.left)*320/rect.width-x,(e.clientY-rect.top)*320/rect.height-y));
  if(Math.min(...distances)<=20) choose(distances.indexOf(Math.min(...distances)));
};
el('time').oninput=()=>{stop();index=Number(el('time').value);draw();};
el('play').onclick=()=>{
  if(timer){stop();return;}
  if(index===frames.length-1) index=0;
  draw(); el('play').textContent='Pause';
  timer=setInterval(()=>{index++;draw();if(index===frames.length-1)stop();},200);
};
try {
  const response=await fetch('./frames.json');
  if(!response.ok) throw Error(response.status);
  frames=await response.json();
  try {
    for (const [tick,side] of JSON.parse(sessionStorage.getItem(draftKey)||'[]')) {
      if ((side===0 || side===1) && frames.some(f=>f.tick===tick && f.uv)) choices.set(tick,side);
    }
  } catch {}
  try {
    turns=JSON.parse(sessionStorage.getItem(draftKey+'.chat')||'[]');
    turns.forEach(showTurn);
  } catch { turns=[]; }
  if(choices.size) el('chat-status').textContent='';
  images=await Promise.all(frames.map(async f=>{
    const pair={};
    await Promise.all(views.map(async view=>{
      const img=new Image();
      img.src='./'+view+'/frame-'+String(f.tick+1).padStart(4,'0')+'.jpg';
      await img.decode();pair[view]=img;
    }));
    return pair;
  }));
  el('time').max=frames.length-1;el('time').disabled=el('play').disabled=false;draw();
} catch { el('status').textContent='The replay could not load. Reload to retry.'; }

function showTurn(turn) {
  const article=document.createElement('article');
  const heading=document.createElement('h3');
  heading.textContent=turn.question;
  const answer=document.createElement('p');
  answer.textContent=turn.answer;
  const note=document.createElement('small');
  note.dataset.version=turn.version;
  note.textContent=turn.version===selectionVersion()?'':'Answered with an earlier wrist selection.';
  article.append(heading,note,answer);
  for(const event of turn.events){
    const button=document.createElement('button');
    button.type='button';
    button.textContent=event.start_s.toFixed(2)+(event.end_tick===event.tick?'':'–'+event.end_s.toFixed(2))+' s · '+event.reading;
    button.onclick=()=>{ if(!images)return; stop();index=frames.findIndex(f=>f.tick===event.tick);draw();el('time').focus(); };
    article.append(button);
  }
  el('answers').append(article);
}
el('question-form').onsubmit=async e=>{
  e.preventDefault();
  const question=el('question').value.trim();
  if(!choices.size || !question || asking)return;
  stop();
  const version=selectionVersion();
  asking=true;draw();el('chat-status').textContent='Reading the corrected replay…';
  try {
    const response=await fetch('../../../wrist-correction-chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question,current_tick:frames[index].tick,choices:[...choices].map(([tick,side])=>({tick,side})),
        history:turns.filter(t=>t.version===version).slice(-4).map(t=>({question:t.question,answer:t.answer}))})});
    if(!response.ok)throw Error(response.status);
    const reply=await response.json();
    if(selectionVersion()!==version){el('chat-status').textContent='Your selection changed. Ask again for the current record.';return;}
    const turn={question,version,...reply};
    turns.push(turn);showTurn(turn);
    try{sessionStorage.setItem(draftKey+'.chat',JSON.stringify(turns));}catch{}
    el('question').value='';el('chat-status').textContent='';
  }catch { el('chat-status').textContent='The coach could not answer. Try again.'; }
  finally { asking=false;draw(); }
};
