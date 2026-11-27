import {reconstructPoint} from '../../9/live/stereo-arm.js';
const el=id=>document.getElementById(id);
const canvases=[...document.querySelectorAll('canvas')];
const fixture=await fetch('fixture.json').then(r=>r.json());
const distance=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
const key='dancecoach.page7.reidentify.v1';
let log=JSON.parse(sessionStorage.getItem(key)||'{"reviews":[],"turns":[]}');
const persist=()=>sessionStorage.setItem(key,JSON.stringify(log));
const latest=()=>log.reviews.at(-1);
let citation=null;
let frame=latest()?34:16;
let drafting=!latest()?.outcome,points=[null,null],generation=0;
function proposed(xyz){
  const candidates=fixture.candidates.flatMap(points=>{
    const p=reconstructPoint(fixture.cal,points);
    return p?[{points,dist:distance(xyz,p.xyz)}]:[];
  }).sort((a,b)=>a.dist-b.dist);
  return candidates[0]?.dist<=350 && (candidates.length===1 || candidates[1].dist-candidates[0].dist>=250)?candidates[0].points:null;
}
const imageCache=new Map();
function loadImage(src){
  if(!imageCache.has(src)){
    const img=new Image();img.src=src;
    imageCache.set(src,img.decode().then(()=>img).catch(error=>{imageCache.delete(src);throw error;}));
  }
  return imageCache.get(src);
}
async function draw(){
  const token=++generation,r=latest();
  el('save').disabled=true;
  el('save').hidden=!drafting;el('restart').hidden=drafting;
  el('uncertain').hidden=!drafting || frame!==34;
  el('discussion').hidden=drafting;
  el('step').textContent='Frame '+frame+' · '+(frame/50).toFixed(2)+' s · '+(drafting?(frame===16?'Identify the dancer':'Independently mark the same dancer'):'Review the saved marks');
  let imgs;
  try{imgs=await Promise.all(['front','orbit'].map(v=>loadImage(v+'-'+frame+'.png')));}
  catch{if(token===generation)el('status').textContent='Camera images could not load. Reload to retry.';return;}
  if(token!==generation)return;
  const taps=drafting?points:(frame===16?r.first:r.later??[null,null]);
  canvases.forEach((c,i)=>{
    const ctx=c.getContext('2d');ctx.drawImage(imgs[i],0,0);
    const view=i?'diagonal':'front';
    const arms=!drafting && citation?.frame===frame && citation.projected_arms?.[view];
    for(const [side,arm] of Object.entries(arms || {})){
      const pts=arm.shoulder_elbow_wrist_px;
      ctx.strokeStyle=side==='left'?'#ff86f0':'#83ff87';ctx.fillStyle=ctx.strokeStyle;
      ctx.lineWidth=3;ctx.beginPath();pts.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();
      for(const [x,y] of pts){ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();}
    }
    if(!drafting && frame===34 && r.proposal){
      const [x,y]=r.proposal[i].map((n,j)=>n*(j?480:640));
      ctx.strokeStyle='cyan';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x-9,y);ctx.lineTo(x+9,y);ctx.moveTo(x,y-9);ctx.lineTo(x,y+9);ctx.stroke();
    }
    if(taps[i]){
      const [x,y]=taps[i].map((n,j)=>n*(j?480:640));
      ctx.strokeStyle='yellow';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.stroke();
    }
  });
  const readings=citation?.shoulder_level_by_side;
  if(readings){
    el('arm-note').textContent='Estimated wrist relative to shoulder · Left (pink): '+readings.left+'. Right (green): '+readings.right+'.';
  }else{
    el('arm-note').textContent='Estimated arm joints · pink for the dancer’s left arm, green for the right.';
  }
  el('arm-note').hidden=drafting || citation?.frame!==frame || !Object.keys(citation?.projected_arms || {}).length;
  el('save').disabled=!drafting || !points.every(Boolean);
  el('save').textContent=frame===16?'Confirm identification':'Check the later observation';
}
canvases.forEach((c,i)=>c.onclick=e=>{
  if(!drafting)return;
  const b=c.getBoundingClientRect();
  points[i]=[(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height];draw();
});
function describe(r){
  if(r.outcome==='unverified')return 'The later identity is unverified. '+(r.proposal?'Cyan crosses show the model proposal.':'The model withheld a proposal.');
  return r.outcome==='withheld'?'The model withheld a later match.':(r.outcome==='agreement'?'The proposal agrees with your later marks.':'The proposal differs from your later marks.')+
    ' Camera offsets: '+r.offsets.map(x=>x.toFixed(1)+' px').join(' / ')+'. Yellow rings show your marks and cyan crosses show the proposal.';
}
el('save').onclick=()=>{
  const p=reconstructPoint(fixture.cal,points);
  if(!p){el('status').textContent='The two marks do not triangulate reliably. Check that both taps identify the same point.';return;}
  if(frame===16){
    const r={id:crypto.randomUUID(),supersedes:latest()?.id??null,first:points,proposal:proposed(p.xyz)};
    log.reviews.push(r);points=[null,null];frame=34;el('status').textContent='';
  }else{
    const r=latest();r.later=points;
    r.offsets=r.proposal?.map((pt,i)=>distance(pt.map((n,j)=>n*(j?480:640)),points[i].map((n,j)=>n*(j?480:640))))??null;
    r.outcome=!r.proposal?'withheld':Math.max(...r.offsets)<=15?'agreement':'disagreement';
    drafting=false;el('status').textContent=describe(r);
  }
  persist();draw();
};
el('uncertain').onclick=()=>{
  if(!drafting || frame!==34)return;
  const r=latest();r.later=null;r.outcome='unverified';drafting=false;
  persist();el('status').textContent=describe(r);draw();
};
el('restart').onclick=()=>{citation=null;frame=16;points=[null,null];drafting=true;el('status').textContent='New identification. Previous answers retain their original evidence.';el('answers').replaceChildren();draw();};
function show(turn){
  const article=document.createElement('article'),msg=document.createElement('p');
  msg.textContent=turn.question+' — '+turn.answer;article.append(msg);
  for(const event of turn.events){
    const b=document.createElement('button');b.textContent='Inspect frame '+event.frame;
    b.onclick=()=>{citation=event;frame=event.frame;draw();};article.append(b);
  }
  el('answers').append(article);
}
const form=document.querySelector('form');
form.onsubmit=async e=>{
  e.preventDefault();const r=latest(),question=form.elements.question.value.trim(),button=form.querySelector('button');
  if(!question || !r?.outcome || drafting || button.disabled)return;
  button.disabled=true;el('restart').disabled=true;
  try{
    const res=await fetch('../../identification-chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      question,history:log.turns.filter(t=>t.review===r.id).slice(-4),first:r.first,later:r.later,proposal:r.proposal,revision:!!r.supersedes})});
    if(!res.ok)throw Error('The coach could not answer. Please retry.');
    const turn={...await res.json(),question,review:r.id};
    log.turns.push(turn);persist();show(turn);form.reset();
  }catch(error){el('status').textContent=error.message;}finally{button.disabled=false;el('restart').disabled=false;}
};
if(latest()?.outcome){el('status').textContent=describe(latest());log.turns.filter(t=>t.review===latest().id).forEach(show);}
await draw();
