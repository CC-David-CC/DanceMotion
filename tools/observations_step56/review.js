/* Operator-only view. Python TemporalReader is the input interface; this is presentation. */
'use strict';
(function(){
  function must(ok,msg){ if(!ok) throw new Error(msg); }
  function snapshot(data, scenario, index){
    must(Number.isInteger(index)&&index>=0&&index<scenario.events.length,'Invalid tick');
    const history=new Map(), seen=new Set(), limit=data.schedules.history_limit_samples_per_stream;
    let current=[], now=null, previous=-Infinity;
    for(let i=0;i<=index;i++){
      const ev=scenario.events[i];now=ev.timestamp_s;
      must(Number.isFinite(now)&&now>previous,'Clock must advance');previous=now;
      const streams=new Set();current=[...ev.observation_ids].sort((a,b)=>data.observations[a].stream_id.localeCompare(data.observations[b].stream_id));
      for(const id of current){
        const r=data.observations[id];must(r&&r.timestamp_s===now,'Non-current source');
        must(!streams.has(r.stream_id)&&!seen.has(id),'Duplicate delivery');
        streams.add(r.stream_id);seen.add(id);
        const old=history.get(r.stream_id)||[];history.set(r.stream_id,[...old,id].slice(-limit));
      }
    }
    return {timestamp_s:now,new_observation_ids:current,
      histories:[...history.keys()].sort().map(s=>({stream_token:s,observation_ids:history.get(s),
        newest_age_s:now-data.observations[history.get(s).at(-1)].timestamp_s}))};
  }
  function modelMetadata(data,packet){
    const row=id=>{const r=data.observations[id];return {observation_token:id,stream_token:r.stream_id,
      timestamp_s:r.timestamp_s,width:r.width,height:r.height};};
    return {timestamp_s:packet.timestamp_s,new_observations:packet.new_observation_ids.map(row),
      histories:packet.histories.map(h=>({stream_token:h.stream_token,newest_age_s:h.newest_age_s,
        observations:h.observation_ids.map(row)}))};
  }
  if(typeof module!=='undefined'&&module.exports) module.exports={snapshot,modelMetadata};
  if(typeof document==='undefined')return;
  const data=JSON.parse(document.getElementById('DATA').textContent), $=id=>document.getElementById(id);
  const scenarios=data.schedules.scenarios, select=$('scenario');
  for(const s of scenarios){const o=document.createElement('option');o.value=s.id;
    o.textContent=s.label+(s.kind==='fixed_subset'?' · '+s.stream_ids.map(x=>data.stream_names[x]).join(' + '):'');select.append(o);}
  select.value='availability_4_2_1_0_4';
  let tick=0, reverse=false, ready=false, playing=false, start=0, startTick=0, raf=null;
  const decoded=new Map();
  function pause(){playing=false;$('play').textContent='Play';if(raf!==null)cancelAnimationFrame(raf);raf=null;}
  function make(tag,txt,cls){const el=document.createElement(tag);if(txt!==undefined)el.textContent=txt;if(cls)el.className=cls;return el;}
  function picture(id,overlay){
    const row=data.observations[id], item=data.images[id], wrap=make('div',undefined,'image');
    const im=make('img');im.src=item.path;im.alt='Recorded observation '+id;wrap.append(im);
    if(overlay){const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox',`0 0 ${row.width} ${row.height}`);
      for(const person of item.people){
        for(const [a,b] of data.edges){const pa=person.joints[a].pixel_xy,pb=person.joints[b].pixel_xy;
          const l=document.createElementNS(ns,'line');l.setAttribute('x1',pa[0]);l.setAttribute('y1',pa[1]);l.setAttribute('x2',pb[0]);l.setAttribute('y2',pb[1]);l.setAttribute('stroke','#ffdd66');l.setAttribute('stroke-width','1.8');svg.append(l);}
        for(const j of Object.values(person.joints)){const c=document.createElementNS(ns,'circle');c.setAttribute('cx',j.pixel_xy[0]);c.setAttribute('cy',j.pixel_xy[1]);c.setAttribute('r','2.6');c.setAttribute('fill','#ffdd66');svg.append(c);}
        const p=person.joints.head.pixel_xy,txt=document.createElementNS(ns,'text');txt.setAttribute('x',p[0]+7);txt.setAttribute('y',p[1]-6);txt.setAttribute('fill','#fff');txt.setAttribute('font-size','15');txt.setAttribute('paint-order','stroke');txt.setAttribute('stroke','#000');txt.setAttribute('stroke-width','2');txt.textContent=person.id;svg.append(txt);
      }wrap.append(svg);
    }return wrap;
  }
  function render(){
    const scenario=scenarios.find(s=>s.id===select.value), p=snapshot(data,scenario,tick);
    const expected=data.reference_trace.scenarios[scenario.id][tick];
    must(JSON.stringify(p)===JSON.stringify({timestamp_s:expected.timestamp_s,new_observation_ids:expected.new_observation_ids,histories:expected.histories.map(h=>({stream_token:h.stream_token,observation_ids:h.observation_ids,newest_age_s:h.newest_age_s}))}),'Viewer causal prefix differs from Python trace');
    $('scrub').value=String(tick);$('privileged').hidden=!$('overlay').checked;
    $('status').textContent=`Sample ${tick+1}/25 · exact t=${p.timestamp_s} s · ${p.new_observation_ids.length} current views · ${p.histories.length} retained stream histories`+(ready?'':' · Loading original images');
    $('current').replaceChildren();let ids=[...p.new_observation_ids];if(reverse)ids.reverse();
    if(!ids.length)$('current').append(make('div','No current observations. No substitute image or model prediction is generated.','gap'));
    for(const id of ids){const r=data.observations[id], card=make('article',undefined,'card');card.dataset.observation=id;
      card.append(make('div',`${data.stream_names[r.stream_id]} · recorded t=${r.timestamp_s}`,'title'));
      card.append(picture(id,$('overlay').checked));$('current').append(card);}
    $('history').replaceChildren();let hs=[...p.histories];if(reverse)hs.reverse();
    for(const h of hs){const card=make('article'),last=h.observation_ids.at(-1),r=data.observations[last];card.dataset.stream=h.stream_token;
      card.append(make('strong',data.stream_names[h.stream_token]));
      card.append(make('p',`Received history: ${h.observation_ids.length} sample(s)`));
      card.append(make('p',`Newest age: ${(h.newest_age_s*1000).toFixed(3)} ms · ${h.newest_age_s===0?'current':'historical only'}`,h.newest_age_s===0?'fresh':'stale'));
      card.append(make('small','Exact received times: '+h.observation_ids.map(x=>data.observations[x].timestamp_s).join(', ')));
      if($('thumbnails').checked){const img=make('img');img.src=data.images[last].path;img.alt=`Historical sample at ${r.timestamp_s}; age ${h.newest_age_s} seconds`;card.append(img);} $('history').append(card);
    }
    $('metadata').textContent=JSON.stringify(modelMetadata(data,p),null,2);
    const target=data.world_targets_by_timestamp[String(p.timestamp_s)];
    $('target').textContent=(ids.length?'Corresponding world sample: ':'Offline world target only; no current image group: ')+target;
    $('back').disabled=tick===0;$('next').disabled=tick===24;
    window.dm56State={tick,scenario:scenario.id,packet:p,ready,playing,reverse};
  }
  function seek(i){pause();tick=Math.max(0,Math.min(24,i));render();}
  function step(now){if(!playing)return;const speed=Number($('speed').value),n=startTick+Math.floor((now-start)/1000*data.presentation_fps*speed);
    if(n!==tick){tick=Math.min(24,n);render();}if(n>=25){pause();render();return;}raf=requestAnimationFrame(step);}
  $('play').onclick=()=>{if(!ready)return;if(playing){pause();render();return;}if(tick===24)tick=0;
    playing=true;start=performance.now();startTick=tick;$('play').textContent='Pause';render();raf=requestAnimationFrame(step);};
  $('scrub').oninput=()=>seek(Number($('scrub').value));$('back').onclick=()=>seek(tick-1);$('next').onclick=()=>seek(tick+1);$('restart').onclick=()=>seek(0);
  $('reverse').onclick=()=>{reverse=!reverse;render();};$('overlay').onchange=render;$('thumbnails').onchange=render;
  select.onchange=()=>seek(0);$('speed').onchange=()=>{pause();render();};
  render();
  Promise.all(Object.entries(data.images).map(([id,item])=>new Promise((resolve,reject)=>{const im=new Image();
    im.onload=()=>{decoded.set(id,im);resolve();};im.onerror=()=>reject(new Error('Could not load original image '+item.path));im.src=item.path;
  }))).then(()=>{ready=true;$('play').disabled=false;render();}).catch(e=>{$('error').textContent=e.message;pause();});
})();
