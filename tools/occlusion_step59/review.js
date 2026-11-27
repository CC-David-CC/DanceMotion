/* Supervisor diagnostic: display existing images and exact measurement records. */
(function(global){'use strict';
function must(v,m){if(!v)throw new Error(m);}
function coverage(samples,views){
 const parts=new Map(),witnesses=samples.map(()=>[]);let unresolved=0;
 samples.forEach((s,i)=>{const key=s.owner_id+' / '+s.primitive;
  if(!parts.has(key))parts.set(key,{key,total:0,exposed:0,unsupported:0,cameras:new Set()});
  const p=parts.get(key);p.total++;
  views.forEach(v=>{must(v.surface_samples.length===samples.length,'Incomplete sample mask');if(v.surface_samples[i][0]===0){witnesses[i].push(v.observation_id);p.cameras.add(v.camera_id);}});
  if(witnesses[i].length)p.exposed++;else{p.unsupported++;if(views.some(v=>v.surface_samples[i][0]===6))unresolved++;}
 });
 return {exposed:witnesses.filter(x=>x.length).length,unsupported:witnesses.filter(x=>!x.length).length,unresolved,
  witnesses:witnesses.map(x=>x.sort()),parts:[...parts.values()].map(p=>({...p,cameras:[...p.cameras].sort()})).sort((a,b)=>a.key.localeCompare(b.key))};
}
function frameIndex(ms,fps,speed,count,start){must([ms,fps,speed,count,start].every(Number.isFinite)&&ms>=0&&fps>0&&speed>0&&Number.isInteger(count)&&count>0&&Number.isInteger(start)&&start>=0&&start<count,'Invalid display clock');return Math.min(count-1,start+Math.floor(ms*fps*speed/1000));}
function selected(frame,cameras,reverse){const seen=new Set(cameras);must(seen.size===cameras.length,'Duplicate camera selection');must(cameras.every(c=>frame.views.some(v=>v.camera_id===c)),'Unknown camera');const v=frame.views.filter(x=>seen.has(x.camera_id));if(reverse)v.reverse();return v;}
const api={coverage,frameIndex,selected};if(typeof module!=='undefined'&&module.exports)module.exports=api;
if(typeof document==='undefined')return;global.DanceMotionOracle59=api;
const $=x=>document.getElementById(x),D=JSON.parse($('DATA').textContent),ns='http://www.w3.org/2000/svg';
must(D.role==='SUPERVISOR_DIAGNOSTIC_NOT_MODEL_INPUT'&&D.frames.length===25,'Invalid diagnostic data');
let cameras=[...D.camera_order],reverse=false,cursor=0,wanted=0,epoch=0,busy=false,failed=false,playing=false,start=0,origin=null,raf=null;
const cache=new Map();function el(t,text){const x=document.createElement(t);if(text!==undefined)x.textContent=text;return x;}
D.camera_order.forEach(c=>{const l=el('label'),i=el('input');i.type='checkbox';i.checked=true;i.value=c;i.onchange=()=>{cameras=[...$('cameras').querySelectorAll('input')].filter(x=>x.checked).map(x=>x.value);seek(cursor);};l.append(i,el('span',c));$('cameras').append(l);});
function updateChoices(a){cameras=a;for(const x of $('cameras').querySelectorAll('input'))x.checked=a.includes(x.value);seek(cursor);}
function pause(){playing=false;origin=null;if(raf!==null)cancelAnimationFrame(raf);raf=null;$('play').textContent='Play';}
function point(svg,xy,fill,title,record,r=2){if(!xy)return;const c=document.createElementNS(ns,'circle');for(const [k,v] of Object.entries({cx:xy[0],cy:xy[1],r,fill,tabindex:0}))c.setAttribute(k,v);const t=document.createElementNS(ns,'title');t.textContent=title;c.append(t);c.onclick=()=>{$('detail').textContent=JSON.stringify(record,null,2);};c.onkeydown=e=>{if(e.key==='Enter'||e.key===' ')c.onclick();};svg.append(c);}
function overlay(view,mode){const svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox',`0 0 ${view.width} ${view.height}`);
 if(mode==='oracle'||mode==='joint')for(const p of view.people){for(const [a,b] of D.edges){const x=p.joints[a].pixel_xy,y=p.joints[b].pixel_xy,l=document.createElementNS(ns,'line');for(const [k,v] of Object.entries({x1:x[0],y1:x[1],x2:y[0],y2:y[1],stroke:'#5de9ef','stroke-width':1.5,'stroke-dasharray':mode==='oracle'?'5 3':'none'}))l.setAttribute(k,v);svg.append(l);}}
 if(mode==='oracle'||mode==='joint'){for(const q of view.joint_evidence){const colors={same_dancer:'#5de9ef',other_dancer:'#ff81dd',environment:'#ff6d6d',no_intersection:'#e6e6e6',outside_camera_domain:'#888'};point(svg,q.pixel_xy,mode==='oracle'?'#9cebf5':colors[q.classification],q.person_id+' / '+q.joint+' / '+q.classification,{...q,complete_target_origin:'simulator_truth_not_prediction',joint_visibility:'not_established'},2.6);}}
 if(mode==='surface'){const colors=['#83ecab','#efba79','#e99149','#ed78cf','#fd7272','#969696','#ffea65'];view.surface_samples.forEach((r,i)=>{point(svg,r[1],colors[r[0]],D.samples[i].owner_id+' / '+D.samples[i].primitive+' / '+D.states[r[0]],{sample:D.samples[i],state:D.states[r[0]],first_object:r[2],distance_before_target_m:r[3],endpoint_competitor:r[4]||null,meaning:'sampled geometric exposure only'},2);});}return svg;}
function paint(index,views,imgs){must(views.length===imgs.length,'Incomplete decoded images');const frame=D.frames[index],fragment=document.createDocumentFragment(),mode=$('mode').value;
 if(!views.length){const gap=el('p','No selected camera observations. Complete simulator truth remains supervisor-only; no prediction or substitute image is generated.');gap.className='zero';fragment.append(gap);}
 views.forEach((v,i)=>{const card=el('article'),head=el('header'),a=el('a','Original PNG');a.href=v.image;a.target='_blank';a.rel='noopener';head.append(el('strong',v.camera_id),a);card.append(head);const wrap=el('div');wrap.className='picture';imgs[i].alt=v.camera_id+' source frame '+frame.frame;wrap.append(imgs[i]);if(mode!=='raw')wrap.append(overlay(v,mode));card.append(wrap);if(mode==='oracle')card.append(el('small','Complete simulator pose, including hidden joints — NOT reconstructed from RGB.'));fragment.append(card);});
 $('views').replaceChildren(fragment);cursor=index;$('scrub').value=String(index);$('status').textContent=`Sample ${index+1}/25 · frame ${frame.frame} · exact t=${frame.time_seconds} s · ${views.length} selected views`;
 const u=coverage(D.samples,views);$('union').textContent=`${u.exposed} / ${D.samples.length} material samples exposed in at least one selected view; ${u.unsupported} have no selected exposure (${u.unresolved} include unresolved boundaries). Complete world target unchanged: ${frame.world_sample_id}`;
 const tbody=document.createDocumentFragment();u.parts.forEach(p=>{const tr=el('tr');[p.key,p.total,p.exposed,p.unsupported,p.cameras.join(', ')||'None'].forEach(t=>tr.append(el('td',String(t))));tbody.append(tr);});$('parts').replaceChildren(tbody);
 $('metadata').textContent=JSON.stringify({timestamp_s:frame.time_seconds,new_observations:views.map(v=>({observation_token:v.observation_id,stream_token:v.stream_id,timestamp_s:frame.time_seconds,width:v.width,height:v.height}))},null,2);
}
async function pump(){if(busy||failed)return;busy=true;try{while(!failed){const ticket=epoch,index=wanted,frame=D.frames[index],views=selected(frame,cameras,reverse);const imgs=await Promise.all(views.map(async v=>{let p=cache.get(v.observation_id);if(!p){p=(async()=>{const im=new Image();im.src=v.image;await im.decode();must(im.naturalWidth===v.width&&im.naturalHeight===v.height,'Wrong image dimensions');return im;})();cache.set(v.observation_id,p);}return p;}));if(ticket!==epoch)continue;paint(index,views,imgs);if(wanted===index)break;}}catch(e){failed=true;pause();$('error').textContent='PREVIEW STOP: '+e.message+'. Last complete sample retained; no partial timestamp is published.';}finally{busy=false;}}
function seek(i){pause();epoch++;wanted=i;pump();}
function tick(now){raf=null;if(!playing||failed)return;if(origin===null)origin=now;wanted=frameIndex(now-origin,D.fps,Number($('speed').value),D.frames.length,start);pump();if(now-origin>=(D.frames.length-start)/D.fps/Number($('speed').value)*1000){pause();return;}raf=requestAnimationFrame(tick);}
$('play').onclick=()=>{if(playing){pause();epoch++;wanted=cursor;return;}playing=true;epoch++;start=cursor===24?0:cursor;wanted=start;origin=null;$('play').textContent='Pause';pump();raf=requestAnimationFrame(tick);};
$('scrub').oninput=()=>seek(Number($('scrub').value));$('previous').onclick=()=>seek(Math.max(0,cursor-1));$('next').onclick=()=>seek(Math.min(24,cursor+1));$('reverse').onclick=()=>{reverse=!reverse;seek(cursor);};$('mode').onchange=()=>seek(cursor);$('speed').onchange=()=>seek(cursor);
$('all').onclick=()=>updateChoices([...D.camera_order]);$('none').onclick=()=>updateChoices([]);$('mobile').onclick=()=>updateChoices(D.camera_order.filter(c=>c==='camera_mobile_001'));
document.addEventListener('visibilitychange',()=>{if(document.hidden){pause();epoch++;wanted=cursor;}});pump();
})(typeof globalThis==='undefined'?this:globalThis);
