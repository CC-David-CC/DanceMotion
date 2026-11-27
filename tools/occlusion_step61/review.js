/* Human-only diagnostic. Display decoding never changes measured evidence. */
(function (global) {
'use strict';
function must(ok, message) { if (!ok) throw new Error(message); }
function select(frame, cameras, reverse) {
  must(new Set(cameras).size === cameras.length, 'Duplicate camera selection');
  must(cameras.every(c => frame.views.some(v => v.camera_id === c)), 'Unknown camera');
  const views = frame.views.filter(v => cameras.includes(v.camera_id));
  return reverse ? views.reverse() : views;
}
function coverage(samples, views, states) {
  const exposed = states.indexOf('exposed_sample'); must(exposed >= 0, 'Missing exposed state');
  const result = {};
  samples.forEach((sample, i) => {
    result[sample.id] = views.filter(v => {
      must(v.surface_samples.length === samples.length && Number.isInteger(v.surface_samples[i][0]) &&
        states[v.surface_samples[i][0]] !== undefined, 'Incomplete or unknown exposure');
      return v.surface_samples[i][0] === exposed;
    }).map(v => v.camera_id).sort();
  });
  return result;
}
function frameIndex(ms, fps, speed, count, start) {
  must([ms,fps,speed,count,start].every(Number.isFinite) && ms >= 0 && fps > 0 && speed > 0 &&
    Number.isInteger(count) && count > 0 && Number.isInteger(start) && start >= 0 && start < count, 'Invalid display clock');
  return Math.min(count - 1, start + Math.floor(ms * fps * speed / 1000));
}
function validate(data) {
  must(data.role === 'SUPERVISOR_DIAGNOSTIC_NOT_MODEL_INPUT' && data.fps === 25 && data.frames.length === 25, 'Wrong diagnostic');
  must(new Set(data.camera_order).size === 5 && data.camera_order.includes(data.new_camera), 'Wrong cameras');
  must(data.witnesses.length === 4 && new Set(data.witnesses.map(w=>w.sample_id)).size === 4, 'Wrong witnesses');
  let last = -Infinity;
  for (const [i,f] of data.frames.entries()) {
    must(f.frame === 701+i*4 && Number.isFinite(f.time_seconds) && f.time_seconds > last, 'Wrong source clock'); last=f.time_seconds;
    must(f.views.length===5 && new Set(f.views.map(v=>v.camera_id)).size===5, 'Incomplete synchronized set');
    for (const v of f.views) must(data.camera_order.includes(v.camera_id) && v.surface_samples.length===data.samples.length, 'Incomplete view');
  }
  for (const w of data.witnesses) must(data.samples[w.sample_index].id === w.sample_id, 'Witness substitution');
  return data;
}
const api = {select, coverage, frameIndex, validate};
if (typeof module !== 'undefined' && module.exports) module.exports = api;
if (typeof document === 'undefined') return;
global.DanceMotionOcclusion61 = api;
const $ = id => document.getElementById(id), D = validate(JSON.parse($('DATA').textContent));
const ns = 'http://www.w3.org/2000/svg';
const colors = {exposed_sample:'#83ecab',occluded_same_part:'#efba79',occluded_same_dancer:'#e99149',
  occluded_other_dancer:'#ed78cf',occluded_environment:'#fd7272',outside_camera_domain:'#969696',boundary_unresolved:'#ffea65'};
const letters = {exposed_sample:'E',occluded_same_part:'S',occluded_same_dancer:'S',occluded_other_dancer:'O',
  occluded_environment:'R',outside_camera_domain:'X',boundary_unresolved:'?'};
let cameras=[...D.camera_order], reverse=false, cursor=0, wanted=0, epoch=0, busy=false, failed=false;
let playing=false, origin=null, start=0, raf=null;
const cache = new Map();
function el(tag, text) { const e=document.createElement(tag); if (text!==undefined) e.textContent=text; return e; }
function pause() { playing=false; origin=null; if (raf!==null) cancelAnimationFrame(raf); raf=null; $('play').textContent='Play'; }
D.camera_order.forEach(c=>{
  const label=el('label'), input=el('input'); input.type='checkbox'; input.checked=true; input.value=c;
  input.onchange=()=>{cameras=[...$('cameras').querySelectorAll('input')].filter(x=>x.checked).map(x=>x.value);seek(cursor);};
  label.append(input, el('span',c)); $('cameras').append(label);
});
function choices(selected) { cameras=selected; for (const x of $('cameras').querySelectorAll('input')) x.checked=selected.includes(x.value); seek(cursor); }
function point(svg, xy, color, detail, radius) {
  if (!xy) return;
  const c=document.createElementNS(ns,'circle');
  for (const [k,v] of Object.entries({cx:xy[0],cy:xy[1],r:radius,fill:color,stroke:radius>3?'#fff':'none','stroke-width':1,tabindex:0})) c.setAttribute(k,v);
  const title=document.createElementNS(ns,'title');title.textContent=detail.state||detail.classification||'Simulator target';c.append(title);
  c.onclick=()=>{$('detail').textContent=JSON.stringify(detail,null,2);};
  c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();c.onclick();}}; svg.append(c);
}
function overlay(view, mode) {
  const svg=document.createElementNS(ns,'svg'); svg.setAttribute('viewBox',`0 0 ${view.width} ${view.height}`);
  if (mode==='oracle'||mode==='joint') {
    for (const p of view.people) for (const [a,b] of D.edges) {
      const x=p.joints[a].pixel_xy, y=p.joints[b].pixel_xy, line=document.createElementNS(ns,'line');
      for (const [k,v] of Object.entries({x1:x[0],y1:x[1],x2:y[0],y2:y[1],stroke:'#5de9ef','stroke-width':1.5,'stroke-dasharray':'5 3'})) line.setAttribute(k,v);
      svg.append(line);
    }
    for (const q of view.joint_evidence) point(svg,q.pixel_xy,mode==='oracle'?'#5de9ef':
      ({same_dancer:'#5de9ef',other_dancer:'#ed78cf',environment:'#fd7272',no_intersection:'#fff',outside_camera_domain:'#969696'}[q.classification]),
      {...q,origin:'simulator_truth_not_prediction',joint_visibility:'not_established'},2.5);
  }
  const indices=mode==='surface'?D.samples.map((_,i)=>i):mode==='witness'?D.witnesses.map(w=>w.sample_index):[];
  for (const i of indices) {
    const r=view.surface_samples[i], s=D.samples[i], state=D.states[r[0]];
    point(svg,r[1],colors[state],{sample:s,camera:view.camera_id,observation_id:view.observation_id,state,
      first_object:r[2],distance_before_target_m:r[3],endpoint_competitor:r[4],first_owner:r[5],
      meaning:'Sampled geometric evidence, not anatomical visibility or model detection.'},mode==='witness'?5:2);
  }
  return svg;
}
function paint(index, views, images) {
  must(views.length===images.length,'Partial decoded set'); const f=D.frames[index],fragment=document.createDocumentFragment(),mode=$('mode').value;
  if (!views.length) { const gap=el('p','No selected camera observations. No substitute image or model prediction. Complete targets remain supervisor-only.');gap.className='zero';fragment.append(gap); }
  views.forEach((v,i)=>{
    const card=el('article'),h=el('header'),a=el('a','Original PNG');a.href=v.image;a.target='_blank';a.rel='noopener';h.append(el('strong',v.camera_id),a);card.append(h);
    const picture=el('div');picture.className='picture';images[i].alt=v.camera_id+' source frame '+f.frame;picture.append(images[i]);
    if(mode!=='raw')picture.append(overlay(v,mode));card.append(picture);
    if(mode==='oracle')card.append(el('small','Complete simulator target including hidden joints. Not a detection.'));
    fragment.append(card);
  });
  const cov=coverage(D.samples,views,D.states), count=Object.values(cov).filter(x=>x.length).length;
  const table=document.createDocumentFragment(), mobile=f.views.find(v=>v.camera_id===D.new_camera);
  for (const w of D.witnesses) {
    const sample=D.samples[w.sample_index], donor=f.views.find(v=>v.camera_id===w.fixed_donor), row=el('tr');
    [sample.owner_id+' / '+sample.primitive+' / '+w.sample_id.slice(8,16),
      D.states[mobile.surface_samples[w.sample_index][0]], w.fixed_donor+' / '+D.states[donor.surface_samples[w.sample_index][0]],
      cov[w.sample_id].join(', ')||'None'].forEach(x=>row.append(el('td',x)));table.append(row);
  }
  // Publish a complete decoded view set and its associated labels together.
  $('views').replaceChildren(fragment);$('witnesses').replaceChildren(table);cursor=index;$('scrub').value=String(index);
  $('status').textContent=`Sample ${index+1}/25 · frame ${f.frame} · exact t=${f.time_seconds} s · ${views.length} synchronized views`;
  const supported=D.witnesses.filter(w=>cov[w.sample_id].length).length;
  $('union').textContent=`${supported}/4 locked targets supported; ${count}/${D.samples.length} sampled points exposed in selected views. Complete target unchanged: ${f.world_sample_id}`;
  for (const b of $('timeline').querySelectorAll('button')) b.setAttribute('aria-current',String(Number(b.dataset.index)===index));
  $('metadata').textContent=JSON.stringify({timestamp_s:f.time_seconds,new_observations:views.map(v=>({observation_token:v.observation_id,
    stream_token:v.stream_id,timestamp_s:f.time_seconds,width:v.width,height:v.height}))},null,2);
}
async function pump() {
  if(busy||failed)return;busy=true;
  try {
    while(!failed) {
      const ticket=epoch,index=wanted,views=select(D.frames[index],cameras,reverse);
      const images=await Promise.all(views.map(async v=>{
        let task=cache.get(v.observation_id);
        if(!task){task=(async()=>{const img=new Image();img.src=v.image;await img.decode();must(img.naturalWidth===v.width&&img.naturalHeight===v.height,'Wrong image dimensions');return img;})();cache.set(v.observation_id,task);}
        return task;
      }));
      if(ticket!==epoch)continue;
      paint(index,views,images);
      const keep=new Set(views.map(v=>v.observation_id));
      for(const key of [...cache.keys()])if(cache.size>15&&!keep.has(key))cache.delete(key);
      if(wanted===index)break;
    }
  } catch(error) {failed=true;pause();$('error').textContent='PREVIEW STOP: '+error.message+'. Last complete timestamp retained; no mixed sample is published.';}
  finally{busy=false;}
}
function seek(index) {must(Number.isInteger(index)&&index>=0&&index<D.frames.length,'Invalid timestamp');pause();epoch++;wanted=index;pump();}
function tick(now) {
  raf=null;if(!playing||failed)return;if(origin===null)origin=now;
  const speed=Number($('speed').value);wanted=frameIndex(now-origin,D.fps,speed,D.frames.length,start);pump();
  if(now-origin>=(D.frames.length-start)/D.fps/speed*1000){pause();return;}raf=requestAnimationFrame(tick);
}
$('play').onclick=()=>{if(failed)return;if(playing){pause();epoch++;wanted=cursor;return;}playing=true;epoch++;start=cursor===24?0:cursor;wanted=start;origin=null;$('play').textContent='Pause';pump();raf=requestAnimationFrame(tick);};
$('scrub').oninput=()=>seek(Number($('scrub').value));$('previous').onclick=()=>seek(Math.max(0,cursor-1));$('next').onclick=()=>seek(Math.min(24,cursor+1));
$('speed').onchange=()=>seek(cursor);$('mode').onchange=()=>seek(cursor);$('reverse').onclick=()=>{reverse=!reverse;seek(cursor);};
$('all').onclick=()=>choices([...D.camera_order]);$('mobile').onclick=()=>choices([D.new_camera]);$('fixed').onclick=()=>choices(D.camera_order.filter(c=>c!==D.new_camera));$('none').onclick=()=>choices([]);
$('before').onclick=()=>seek(0);$('during').onclick=()=>seek(12);$('after').onclick=()=>seek(24);
for(const w of D.witnesses) {
  const s=D.samples[w.sample_index],label=el('strong',s.owner_id+' / '+s.primitive),track=el('div');track.className='track';
  D.frames.forEach((f,i)=>{
    const v=f.views.find(v=>v.camera_id===D.new_camera), state=D.states[v.surface_samples[w.sample_index][0]],b=el('button',letters[state]);
    b.className='cell';b.style.background=colors[state];b.dataset.index=String(i);b.title=`Sample ${i+1}, frame ${f.frame}, exact t=${f.time_seconds}: ${state}`;
    b.setAttribute('aria-label',b.title);b.onclick=()=>seek(i);track.append(b);
  });$('timeline').append(label,track);
}
$('changes').textContent=JSON.stringify(D.timeline.witnesses,null,2);
document.addEventListener('visibilitychange',()=>{if(document.hidden){pause();epoch++;wanted=cursor;}});
pump();
})(typeof globalThis==='undefined'?this:globalThis);
