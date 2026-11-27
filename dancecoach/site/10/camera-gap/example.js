import {addGapReplay} from '../../9/live/gap-replay.js';
const player=document.querySelector('#player');
try{
  const response=await fetch('./retry.json');
  if(!response.ok)throw Error();
  const raw=await response.arrayBuffer();
  const data=JSON.parse(new TextDecoder().decode(raw));
  const selector=document.querySelector('#overlay'),reading=document.querySelector('#measurement');
  let scores;
  function drawArm(canvas,points,color){
    const ctx=canvas.getContext('2d');
    ctx.save();ctx.scale(canvas.width/320,canvas.height/320);
    ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();
    points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();
    const [x,y]=points[2];ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.stroke();ctx.restore();
  }
  function overlay(canvas,f){
    const row=scores?.frames.find(r=>r.frame===f.frame);
    if(!selector.value || !row){reading.textContent='';return;}
    const estimate=row.estimates[selector.value];
    drawArm(canvas,row.nearest_points,'#42dddd');
    if(estimate)drawArm(canvas,estimate.points,'#ffe24d');
    const h=estimate?'Yellow estimate '+estimate.projected_height.toFixed(3):'Observer measurement unavailable';
    reading.textContent='Camera 2 frame '+f.frame+' · '+h+' · cyan nearest render '+row.nearest_height.toFixed(3)+
      ' projected arm lengths above shoulder (negative is below). Similar renders span '+
      row.height_range.map(x=>x.toFixed(3)).join(' to ')+'.';
  }
  addGapReplay(player,data.camera,data.gap,f=>{
    const bytes=Uint8Array.from(atob(data.images[f.image].split(',')[1]),c=>c.charCodeAt(0));
    return new Blob([bytes],{type:'image/jpeg'});
  },overlay);
  player.querySelector('input').dispatchEvent(new Event('input'));
  document.querySelector('#answer').textContent=data.answer;
  document.querySelector('#comparison').textContent=data.comparison;
  const wrist=await fetch('./wrist.json').catch(()=>null);
  if(wrist?.ok){
    scores=await wrist.json().catch(()=>null);
    const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',raw));
    if(Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('')===scores?.fixture_sha256){
      selector.disabled=false;
      const slider=player.querySelector('input');
      selector.onchange=()=>slider.dispatchEvent(new Event('input'));
      const jump=document.querySelector('#disagree');
      jump.hidden=false;
      jump.onclick=()=>{
        selector.value='original';slider.value=data.gap.frames.findIndex(f=>f.frame===64);
        selector.onchange();
      };
    }
  }
}catch{player.textContent='The saved camera evidence could not be loaded. Reload to retry.';}

const orbit=document.querySelector('#orbit-replay');
for(const button of document.querySelectorAll('[data-orbit-time]')){
  button.onclick=()=>{
    orbit.pause();
    orbit.currentTime=Number(button.dataset.orbitTime)+0.001;
    orbit.scrollIntoView({block:'center'});
  };
}
