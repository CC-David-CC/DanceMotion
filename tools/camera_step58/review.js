/* Displays shared Python-reader packets. No camera/pose/temporal inference. */
(function(global){
'use strict';
function must(ok,msg){if(!ok)throw new Error(msg);}
function frameIndex(ms,fps,speed,count,start){
 must([ms,fps,speed,count,start].every(Number.isFinite)&&ms>=0&&fps>0&&speed>0&&Number.isInteger(count)&&count>0&&Number.isInteger(start)&&start>=0&&start<count,'Invalid display clock');
 return Math.min(count-1,start+Math.floor(ms*fps*speed/1000));
}
function validate(data){
 must(data&&data.role==='PRIVILEGED_DIAGNOSTIC_NOT_MODEL_INPUT'&&data.fps===25,'Invalid diagnostic payload');
 const scenarios=data.trace.scenarios,keys=new Set();
 must(Array.isArray(scenarios)&&scenarios.length>0,'No scenarios');
 for(const scenario of scenarios){
  must(!keys.has(scenario.id),'Duplicate scenario');keys.add(scenario.id);
  must(scenario.packets.length===25,'Missing samples');
  let last=-Infinity;
  for(const p of scenario.packets){
   must(Number.isFinite(p.timestamp_s)&&p.timestamp_s>last,'Nonmonotonic source time');last=p.timestamp_s;
   const streams=new Set();let frame=null;
   for(const id of p.new_observation_ids){
    const r=data.observations[id],im=data.images[id];
    must(r&&im&&r.timestamp_s===p.timestamp_s&&!streams.has(r.stream_id),'Mismatched sample');streams.add(r.stream_id);
    must(Number.isInteger(im.source_frame)&&(frame===null||frame===im.source_frame),'Cross-view frame mismatch');frame=im.source_frame;
   }
   must(streams.size===scenario.stream_ids.length&&scenario.stream_ids.every(x=>streams.has(x)),'Missing current view');
  }
 }
 must(keys.has(data.default_scenario_id),'Unknown default');return data;
}
function frameFor(data,scenario,index,reverse){
 must(Number.isInteger(index)&&index>=0&&index<scenario.packets.length,'Invalid cursor');
 const packet=scenario.packets[index],ids=[...packet.new_observation_ids];
 if(reverse)ids.reverse();return {packet,ids};
}
async function loadFrame(data,ids,load){return Promise.all(ids.map(id=>load(id,data.images[id],data.observations[id])));}
const api={frameIndex,validate,frameFor,loadFrame};if(typeof module!=='undefined'&&module.exports)module.exports=api;
if(typeof document==='undefined')return;global.DanceMotionSequence58=api;
const $=id=>document.getElementById(id),data=validate(JSON.parse($('DATA').textContent));
const select=$('scenario');for(const s of data.trace.scenarios){const o=document.createElement('option');o.value=s.id;o.textContent=s.label;select.append(o);}select.value=data.default_scenario_id;
const cache=new Map();let cursor=-1,wanted=0,reverse=false,busy=false,failed=false,epoch=0,playing=false,origin=null,start=0,raf=null;
const scenario=()=>data.trace.scenarios.find(x=>x.id===select.value);
function pause(cancel){playing=false;origin=null;if(raf!==null)cancelAnimationFrame(raf);raf=null;$('play').textContent='Play';if(cancel){epoch++;wanted=Math.max(0,cursor);}}
function el(tag,txt,cls){const x=document.createElement(tag);if(txt!==undefined)x.textContent=txt;if(cls)x.className=cls;return x;}
function overlay(id){
 const r=data.observations[id],ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox',`0 0 ${r.width} ${r.height}`);
 for(const p of data.images[id].people){
  for(const [a,b] of data.edges){const x=p.joints[a].pixel_xy,y=p.joints[b].pixel_xy,l=document.createElementNS(ns,'line');for(const [k,v] of Object.entries({x1:x[0],y1:x[1],x2:y[0],y2:y[1],stroke:'#00e9ea','stroke-width':1.6}))l.setAttribute(k,v);svg.append(l);}
  for(const j of Object.values(p.joints)){const c=document.createElementNS(ns,'circle');for(const [k,v] of Object.entries({cx:j.pixel_xy[0],cy:j.pixel_xy[1],r:2.3,fill:'#ffcf39'}))c.setAttribute(k,v);svg.append(c);}
  const xy=p.joints.head.pixel_xy,t=document.createElementNS(ns,'text');for(const [k,v] of Object.entries({x:xy[0]+7,y:xy[1]-5,fill:'#fff','font-size':13,stroke:'#111','stroke-width':.4}))t.setAttribute(k,v);t.textContent=p.id;svg.append(t);
 }return svg;
}
function paint(index,packet,ids,decoded){
 must(decoded.length===ids.length,'Incomplete decoded view set');const group=document.createDocumentFragment();
 ids.forEach((id,i)=>{const r=data.observations[id],im=data.images[id],card=el('article'),head=el('header'),link=el('a','Original PNG');
  link.href=im.path;link.target='_blank';link.rel='noopener';head.append(el('strong',data.stream_names[r.stream_id]),link);card.append(head);
  const wrap=el('div',undefined,'picture');decoded[i].alt=`${data.stream_names[r.stream_id]} · source frame ${im.source_frame}`;wrap.append(decoded[i]);if($('overlay').checked)wrap.append(overlay(id));card.append(wrap);group.append(card);});
 $('views').replaceChildren(group);cursor=index;$('scrub').value=String(index);
 $('status').textContent=`Sample ${index+1}/25 · source frame ${data.images[ids[0]].source_frame} · exact t=${packet.timestamp_s} s · ${ids.length} synchronized views · ${data.phases[String(packet.timestamp_s)]}`;
 $('metadata').textContent=JSON.stringify({timestamp_s:packet.timestamp_s,new_observations:ids.map(id=>{const r=data.observations[id];return {observation_token:id,stream_token:r.stream_id,timestamp_s:r.timestamp_s,width:r.width,height:r.height};}),histories:packet.histories},null,2);
 $('privileged').hidden=!$('overlay').checked;$('target').textContent='Unchanged world target: '+data.world_targets[String(packet.timestamp_s)];
 const moving=Object.keys(data.camera_samples).find(id=>data.observations[id].timestamp_s===packet.timestamp_s);
 $('camera').textContent=JSON.stringify(data.camera_samples[moving],null,2);
 document.querySelectorAll('[data-ready]').forEach(x=>x.disabled=false);
}
async function pump(){
 if(busy||failed)return;busy=true;
 try{while(!failed){
  const target=wanted,ticket=epoch,s=scenario(),key=s.id+':'+target,frame=frameFor(data,s,target,false);let decoded=cache.get(key);
  if(!decoded){decoded=await loadFrame(data,frame.ids,async(id,im,r)=>{const img=new Image();img.src=im.path;await img.decode();must(img.naturalWidth===r.width&&img.naturalHeight===r.height,'Wrong image dimensions');return img;});cache.set(key,decoded);while(cache.size>3)cache.delete(cache.keys().next().value);}
  if(ticket!==epoch)continue;const ids=[...frame.ids],shown=[...decoded];if(reverse){ids.reverse();shown.reverse();}
  paint(target,frame.packet,ids,shown);if(wanted===target)break;
 }}catch(e){failed=true;pause(false);$('error').textContent='PREVIEW STOP: '+e.message+'. The last complete sample remains; no partial view set is published.';document.querySelectorAll('[data-ready]').forEach(x=>x.disabled=true);select.disabled=true;}
 finally{busy=false;}
}
function seek(i){pause(false);epoch++;wanted=i;pump();}
function tick(now){raf=null;if(!playing||failed)return;if(origin===null)origin=now;const ms=now-origin,speed=Number($('speed').value);wanted=frameIndex(ms,data.fps,speed,25,start);pump();
 if(ms>=(25-start)/data.fps/speed*1000){if(!$('loop').checked){pause(false);return;}start=0;origin=now;epoch++;wanted=0;pump();}raf=requestAnimationFrame(tick);}
$('play').onclick=()=>{if(playing){pause(true);return;}playing=true;epoch++;start=cursor===24?0:Math.max(0,cursor);wanted=start;origin=null;$('play').textContent='Pause';pump();raf=requestAnimationFrame(tick);};
$('scrub').oninput=()=>seek(Number($('scrub').value));$('previous').onclick=()=>seek(Math.max(0,cursor-1));$('next').onclick=()=>seek(Math.min(24,cursor+1));
$('speed').onchange=()=>pause(true);select.onchange=()=>{cache.clear();seek(Math.max(0,cursor));};$('reverse').onclick=()=>{reverse=!reverse;seek(Math.max(0,cursor));};$('overlay').onchange=()=>seek(Math.max(0,cursor));
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause(true);});pump();
})(typeof globalThis==='undefined'?this:globalThis);
