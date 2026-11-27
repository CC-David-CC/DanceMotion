import {reconstructPoint} from '../../9/live/stereo-arm.js';

const el=id=>document.getElementById(id);
const canvases=Array.from(document.querySelectorAll('canvas'));
const views=['front','oblique'];
let take,rig,index,images,points,history,version=0,busy;
const cache=new Map();
let suggestions=null,assisted=[false,false];
let turns=[],asking=false,session;
const draftKey='dancecoach.wrist-review.tab.v1';
function remember(){
  if(!rig || !images)return;
  try{sessionStorage.setItem(draftKey,JSON.stringify({session,take,index,points,history,turns,editing,assisted,suggest:el('suggest').checked,full:el('full').checked}));}catch{}
}
function previousDraft(){
  try{
    const saved=JSON.parse(sessionStorage.getItem(draftKey));
    if(saved && ['right912small','wave914small'].includes(saved.take) && Array.isArray(saved.history) &&
       Array.isArray(saved.turns) && Array.isArray(saved.points) && saved.points.length===2 &&
       Number.isInteger(saved.index) && saved.index>=0 && saved.index<(saved.take==='right912small'?18:25))return saved;
  }catch{}
  return null;
}
async function load(view,tick,extension){
  const url='./'+take+'/'+view+'/'+tick+'.'+extension;
  if(!cache.has(url))cache.set(url,(async()=>{
    const img=new Image();img.src=url;await img.decode();
    if(extension==='jpg')return img;
    const canvas=document.createElement('canvas');canvas.width=canvas.height=320;
    const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);
    return ctx.getImageData(0,0,320,320).data;
  })());
  try{return await cache.get(url);}catch(error){cache.delete(url);throw error;}
}
function measurement(){
  if(points.some(p=>!p))return null;
  const {r,t}=rig.rows[index];
  const cal={r,t,k:rig.k,d:[[0,0,0,0,0],[0,0,0,0,0]],sizes:[[320,320],[320,320]]};
  return reconstructPoint(cal,points.map(p=>p.map(n=>n/320)));
}
function display(note){
  const point=measurement(),tick=rig.rows[index].tick;
  const shown=el('suggest').checked;
  const suggestion=shown?suggestions?.samples[tick]:null;
  el('suggest-status').textContent=shown?(suggestion?'Inspect the purple crosses before selecting the wrist.':
    suggestions?'No stereo suggestion at this sample.':'Model suggestions unavailable.'):'';
  canvases.forEach((canvas,i)=>{
    const ctx=canvas.getContext('2d');ctx.drawImage(images[i],0,0);
    if(suggestion){
      const [x,y]=suggestion[i];ctx.save();ctx.strokeStyle='#d782ff';ctx.lineWidth=2;ctx.beginPath();
      ctx.moveTo(x-6,y);ctx.lineTo(x+6,y);ctx.moveTo(x,y-6);ctx.lineTo(x,y+6);ctx.stroke();ctx.restore();
    }
    if(!points[i])return;
    const [x,y]=points[i];ctx.beginPath();ctx.arc(x,y,6,0,2*Math.PI);
    ctx.strokeStyle='yellow';ctx.lineWidth=2;ctx.stroke();
  });
  el('time').textContent=(tick/50).toFixed(2)+' s · sample '+(index+1)+' of '+rig.rows.length;
  el('reading').textContent=note+(point?' · Front camera depth '+(point.xyz[2]/10).toFixed(1)+' cm · reprojection error '+point.error.toFixed(2)+' px.':'');
  el('advance').disabled=busy || !point || index===rig.rows.length-1;
  el('skip').disabled=busy || index===rig.rows.length-1;
  el('save').disabled=!history.length;el('ask').disabled=asking || !history.length;remember();
}
function record(method,extra={}){
  const result=measurement();
  history.push({tick:rig.rows[index].tick,time_s:rig.rows[index].tick/50,method,points:structuredClone(points),
    xyz_front_camera_mm:result?.xyz??null,reprojection_px:result?.error??null,...extra});
}
let editing=false;
canvases.forEach((c,i)=>c.onclick=e=>{
  if(busy || !rig || !images)return;
  if(!editing){points=[null,null];assisted=[false,false];editing=true;}
  const bounds=c.getBoundingClientRect();
  assisted[i]=Boolean(el('suggest').checked && suggestions?.samples[rig.rows[index].tick]);
  points[i]=[(e.clientX-bounds.left)*320/bounds.width,(e.clientY-bounds.top)*320/bounds.height];
  if(points.some(p=>!p)){display('Tap the same wrist in the other view.');return;}
  const measured=measurement(),suggestion=suggestions?.samples[rig.rows[index].tick];
  record('reviewer selection',assisted.some(Boolean) && suggestion?
    {visible_suggestion:{points:suggestion,shown_during_tap:[...assisted],producer:suggestions.producer,frozen_sha256:suggestions.frozen_sha256}}:{});
  editing=!measured;
  display(measured?'Reviewer identified the right wrist in both views.':'Camera rays disagree. Adjust the selections.');
});
async function next(skip=false){
  if((skip?el('skip'):el('advance')).disabled)return;
  const run=version,tick=rig.rows[index+1].tick,full=el('full').checked;busy=true;el('advance').disabled=el('skip').disabled=true;
  try{
    if(skip){
      const rgb=await Promise.all(views.map(v=>load(v,tick,'jpg')));
      if(run!==version)return;
      points=[null,null];assisted=[false,false];record('reviewer skipped unclear sample');
      images=rgb;index++;busy=false;editing=true;
      display('Identify the right wrist when it becomes visible.');return;
    }
    const [rgb,flows]=await Promise.all(['jpg','png'].map(ext=>Promise.all(views.map(v=>load(v,ext==='png' && full?tick+'-full':tick,ext)))));
    if(run!==version)return;
    const errors=[];
    points=points.map(([x,y],i)=>{
      const loc=4*(Math.min(319,Math.round(y))*320+Math.min(319,Math.round(x))),flow=flows[i];
      const px=x+(flow[loc]-128)/2,py=y+(flow[loc+1]-128)/2,error=flow[loc+2]/10;
      errors.push(error);
      return error<=2 && px>=0 && px<319 && py>=0 && py<319 ? [px,py] : null;
    });
    images=rgb;index++;busy=false;editing=false;
    const ok=measurement();
    record('RGB optical flow',{source_hz:full?50:5,round_trip_px:errors});
    if(!ok)points=[null,null];
    display(ok?'Tracked from the previous sample.':'Track interrupted. Identify the right wrist again in both views.');
  }catch(e){if(run===version){busy=false;display('Could not load this sample. Try again.');}}
}
async function start(saved=null){
  if(saved)el('take').value=saved.take;
  const run=++version;take=el('take').value;cache.clear();busy=true;rig=null;images=null;suggestions=null;el('suggest').checked=!!saved?.suggest;el('suggest-status').textContent='';
  session=saved?.session??crypto.randomUUID();history=saved?.history??[];turns=saved?.turns??[];asking=false;el('ask').disabled=true;el('answers').replaceChildren();el('chat-status').textContent='';el('question-form').reset();points=saved?.points??[null,null];assisted=saved?.assisted??[false,false];index=saved?.index??0;editing=saved?.editing??true;
  el('advance').disabled=el('skip').disabled=el('save').disabled=true;el('reading').textContent='Loading cameras…';el('time').textContent='';
  for(const c of canvases)c.getContext('2d').clearRect(0,0,320,320);
  try{
    const [config,advice,rgb]=await Promise.all([fetch('./'+take+'/rig.json').then(r=>r.json()),fetch('./'+take+'/suggestions.json').then(r=>r.json()).catch(()=>null),Promise.all(views.map(v=>load(v,index*10,'jpg')))]);
    if(run!==version)return;
    rig=config;suggestions=advice;images=rgb;busy=false;
    if(saved){el('full').checked=saved.full;turns.forEach(showAnswer);}
    display(saved?'Review restored in this tab.':'Identify the right wrist in both views.');
  }catch(e){if(run===version)el('reading').textContent='Could not load the recording. Use Restart to retry.';}
}
el('save').onclick=()=>{
  const blob=new Blob([JSON.stringify({format:'dancecoach-wrist-review-v1',subject:'simulated dancer',session,take,side:'right',views,observations:history,conversation:turns},null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=take+'-wrist-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
el('suggest').onchange=()=>{if(images && rig && !busy)display(editing?'Identify the same wrist in both views.':'Review the current sample.');};
el('advance').onclick=()=>next();el('skip').onclick=()=>next(true);el('reset').onclick=()=>start();el('take').onchange=()=>start();el('full').onchange=remember;start(previousDraft());

function showAnswer(turn){
  const article=document.createElement('article'), heading=document.createElement('strong'),answer=document.createElement('p');
  heading.textContent=turn.question;answer.textContent=turn.answer;article.append(heading,answer);
  const evidence=document.createElement('div');evidence.className='views';
  for(const event of turn.events){
    const button=document.createElement('button');
    button.textContent=event.time_s.toFixed(2)+' s · '+event.method+' · observation '+event.id.slice(1);
    button.onclick=async()=>{
      const run=version,request=event.id; evidence.dataset.request=request;
      try{
        const pair=await Promise.all(views.map(v=>load(v,event.tick,'jpg')));
        if(run!==version || evidence.dataset.request!==request)return;
        evidence.replaceChildren(...pair.map((image,i)=>{
          const fig=document.createElement('figure'),cap=document.createElement('figcaption'),c=document.createElement('canvas');
          c.width=c.height=320;const ctx=c.getContext('2d');ctx.drawImage(image,0,0);
          const p=history[Number(event.id.slice(1))-1].points[i];
          if(p){ctx.strokeStyle='yellow';ctx.lineWidth=2;ctx.beginPath();ctx.arc(...p,6,0,2*Math.PI);ctx.stroke();}
          cap.textContent=views[i]+' · '+button.textContent;fig.append(cap,c);return fig;
        }));
      }catch{if(run===version && evidence.dataset.request===request)evidence.textContent='Could not load the cited images. Select the observation to retry.';}
    };
    article.append(button);
  }
  article.append(evidence);el('answers').append(article);
}

el('question-form').onsubmit=async e=>{
  e.preventDefault();const question=el('question').value.trim();
  if(!question || !history.length || asking)return;
  const run=version,current_tick=rig.rows[index].tick,count=history.length;
  const offset=Math.max(0,count-100);
  const observations=history.slice(offset).map((row,i)=>({number:offset+i+1,tick:row.tick,method:row.method,vitpose_visible_at_tap:Boolean(row.visible_suggestion),
    depth_cm:row.xyz_front_camera_mm?Number((row.xyz_front_camera_mm[2]/10).toFixed(2)):null}));
  asking=true;el('ask').disabled=true;el('chat-status').textContent='Reading your observations…';
  try{
    const dialogue=turns.slice(-4).map(turn=>({question:turn.question,
      answer:turn.answer+' [observations '+turn.events.map(e=>e.id).join(', ')+']'}));
    const response=await fetch('../../wrist-review-chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question,take,current_tick,observations,history:dialogue})});
    if(!response.ok)throw Error();
    const reply=await response.json();if(run!==version)return;
    const turn={question,...reply,current_tick,through_observation:count};
    turns.push(turn);remember();showAnswer(turn);el('question-form').reset();el('chat-status').textContent='';
  }catch{if(run===version)el('chat-status').textContent='The coach could not answer. Your observations are still here.';}
  finally{if(run===version){asking=false;el('ask').disabled=!history.length;}}
};
