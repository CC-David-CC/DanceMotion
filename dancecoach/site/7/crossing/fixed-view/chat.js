const video=document.querySelector('video'),form=document.querySelector('form');
const {events}=await fetch('observations.json').then(r=>r.json());
const key='dancecoach.fixed-view-crossing.v1';
const turns=JSON.parse(sessionStorage.getItem(key)||'[]');
function seek(time){video.pause();video.currentTime=time;}
document.querySelector('#cross').onclick=()=>seek(.88);
function frame(){return Math.max(0,Math.min(100,Math.floor(video.currentTime*50+1e-6)));}
function showSample(){
  const t=frame()/50;
  const e=events.find(e=>e.start_s<=t && e.end_s>=t);
  document.querySelector('#sample').textContent=t.toFixed(2)+' s · '+(e?.label||'Unavailable');
}
video.ontimeupdate=video.onseeked=showSample;showSample();
function display(turn){
  const el=document.createElement('article'),q=document.createElement('strong'),answer=document.createElement('p');
  q.textContent=turn.question+' ('+turn.at.toFixed(2)+' s)';answer.textContent=turn.answer;el.append(q,answer);
  for(const e of turn.events){
    const btn=document.createElement('button');btn.textContent=e.label+' · '+e.start_s.toFixed(2)+' s';
    btn.onclick=()=>seek(e.start_s);el.append(btn);
  }
  document.querySelector('#history').append(el);
}
turns.forEach(display);
form.onsubmit=async e=>{
  e.preventDefault();video.pause();const t=frame(),question=form.elements.question.value.trim();if(!question)return;
  const btn=form.querySelector('button'),status=document.querySelector('#status');
  btn.disabled=true;status.textContent='Reading track observations…';
  try{
    const r=await fetch('../../../occlusion-chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      question,history:turns.slice(-4),crossing_tick:t})});
    if(!r.ok)throw Error();
    const turn={...await r.json(),question,at:t/50};turns.push(turn);display(turn);
    sessionStorage.setItem(key,JSON.stringify(turns));form.reset();status.textContent='';
  }catch{status.textContent='The coach could not answer. Please retry.';}finally{btn.disabled=false;}
};

function enableControls(){
  document.querySelector('#cross').disabled=false;
  form.querySelector('button').disabled=false;
}
if(video.readyState>=1)enableControls();else video.addEventListener('loadedmetadata',enableControls,{once:true});
