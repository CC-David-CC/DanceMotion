const v=document.querySelector('video'),menu=document.querySelector('#candidate'),sel=document.querySelector('#selection');
const form=document.querySelector('form'),status=document.querySelector('#status'),submit=form.querySelector('button');
const key='dancecoach.travel.v1',stored=JSON.parse(sessionStorage.getItem(key)||'{"changes":[],"turns":[]}');
const save=()=>sessionStorage.setItem(key,JSON.stringify(stored));
const [obs,score]=await Promise.all(['observations.json','evaluation.json'].map(path=>fetch(path).then(r=>r.json())));
const anchors=Object.values(obs.anchors),at=t=>anchors.filter(a=>a.frame===t);
const tick=()=>Math.max(0,Math.min(100,Math.floor(v.currentTime*50+1e-6)));
const subject=()=>obs.anchors[stored.changes.at(-1)?.id];
function seek(t){v.pause();v.currentTime=t/50;}
function show(){
  const t=tick(),a=subject(),options=at(t);
  menu.replaceChildren(new Option(options.length?'Choose a detection':'No torso detection',''));
  for(const p of options)menu.add(new Option('#'+p.number+' · x '+Math.round(p.x_px)+' px',p.id));
  menu.disabled=!v.paused || !options.length;
  if(a?.frame===t)menu.value=a.id;
  sel.textContent=a?'Selected fixed camera #'+a.number+' at '+a.start_s.toFixed(2)+' s'+(a.track?' · estimated track '+a.track: ' · no established track')+'.':'No dancer selected.';
}
menu.onchange=()=>{if(!menu.value)return;stored.changes.push({id:menu.value,supersedes:subject()?.id??null,afterTurn:stored.turns.length});save();show();};
const crossing=score.views.front.order_reversals[0];
document.querySelector('#cross').onclick=()=>seek(crossing);
const multi=[...new Set(anchors.map(a=>a.frame))].filter(t=>at(t).length>=2);
document.querySelector('#find').onclick=()=>seek(multi.find(t=>t>tick())??multi[0]);
function ready(){document.querySelector('#cross').disabled=false;document.querySelector('#find').disabled=!multi.length;submit.disabled=false;show();}
for(const e of ['timeupdate','seeked','pause','play'])v.addEventListener(e,show);
if(v.readyState>=1)ready();else v.addEventListener('loadedmetadata',ready,{once:true});
const counts=score.counts;
document.querySelector('#score').textContent='The fixed-camera pelvis order reversed at '+(crossing/50).toFixed(2)+' s. Across 202 possible dancer observations the evaluator verified '+(counts.stereo_correct||0)+' two-camera and '+(counts.fixed_correct||0)+' fixed-only observations against their initial identities. '+Object.keys(score.tracks).length+' track identifiers were issued. Fixed-only tracking associated the wrong dancer on '+(counts.fixed_wrong||0)+' frames. Neither dancer had a verified stereo identity before and after the crossing.';
function display(turn){
  const article=document.createElement('article'),q=document.createElement('strong'),answer=document.createElement('p');
  q.textContent=turn.question+' · '+(turn.tick/50).toFixed(2)+' s';answer.textContent=turn.answer;article.append(q,answer);
  for(const e of turn.events){const b=document.createElement('button');b.textContent=e.label+' · '+e.start_s.toFixed(2)+' s';b.onclick=()=>seek(Math.round(e.start_s*50));article.append(b);}
  document.querySelector('#history').append(article);
}
stored.turns.forEach(display);
form.onsubmit=async e=>{
  e.preventDefault();v.pause();const t=tick(),a=subject(),question=form.elements.question.value.trim();if(!question)return;
  submit.disabled=true;menu.disabled=true;status.textContent='Reading the selected observations…';
  try{
    const r=await fetch('../../occlusion-chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      question,travel_tick:t,travel_anchor:a?.id??null,history:stored.turns.filter(x=>x.anchor===(a?.id??null)).slice(-4)})});
    if(!r.ok)throw Error();
    const turn={...await r.json(),question,tick:t,anchor:a?.id??null};stored.turns.push(turn);save();display(turn);form.reset();status.textContent='';
  }catch{status.textContent='The coach could not answer. Please retry.';}finally{submit.disabled=false;show();}
};
