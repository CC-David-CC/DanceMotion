/* One shared cursor. A frame is published only as a complete decoded camera quartet. */
(function (global) {
  'use strict';
  function frameIndex(elapsedMs, rate, speed, count, startIndex) {
    if (![elapsedMs,rate,speed,count,startIndex].every(Number.isFinite) ||
        elapsedMs < 0 || rate <= 0 || speed <= 0 || !Number.isInteger(count) || count < 1 ||
        !Number.isInteger(startIndex) || startIndex < 0 || startIndex >= count) throw new Error('Invalid playback clock');
    return Math.min(count-1, startIndex + Math.floor(elapsedMs*rate*speed/1000));
  }
  function validate(view) {
    if (!view || !Array.isArray(view.frames) || view.frames.length < 2 ||
        !Array.isArray(view.cameras) || view.cameras.length !== 4 ||
        new Set(view.cameras).size !== 4 || !(view.fps > 0)) throw new Error('Invalid sequence');
    let identities=null;
    if(view.recording_instances){
      const entries=view.recording_instances.instances;
      if(!Array.isArray(entries)||entries.length<1||entries.length>10)throw new Error('Invalid instance list');
      identities=entries.map(v=>v.id);
      if(new Set(identities).size!==identities.length)throw new Error('Duplicate scene identity');
    }
    view.frames.forEach((f,i) => {
      if (f.capture_index !== i || !Number.isFinite(f.source_time_seconds) ||
          !Number.isInteger(f.source_frame) ||
          (i && (f.source_frame <= view.frames[i-1].source_frame ||
                 f.source_time_seconds <= view.frames[i-1].source_time_seconds)) ||
          f.images.length !== 4) throw new Error('Invalid shared sample clock');
      f.images.forEach((image,c) => {
        if (image.camera_id !== view.cameras[c] || image.source_frame !== f.source_frame ||
            image.time_seconds !== f.source_time_seconds) throw new Error('Cross-camera time mismatch');
        if(identities && (!Array.isArray(image.people) || image.people.length!==identities.length ||
           image.people.some((p,i)=>p.id!==identities[i])))throw new Error('Cross-camera identity mismatch');
      });
    });
    return view;
  }
  async function loadFrame(view,index,load) {
    if (!Number.isInteger(index) || index < 0 || index >= view.frames.length) throw new Error('Bad cursor');
    return Promise.all(view.frames[index].images.map(load));
  }
  function drawFrame(view,decoded,index,draw) {
    if (!Number.isInteger(index) || index < 0 || index >= view.frames.length) throw new Error('Bad cursor');
    if (!Array.isArray(decoded) || decoded.length !== 4) throw new Error('Incomplete decoded sample');
    const frame=view.frames[index];
    frame.images.forEach((image,c) => draw(c,decoded[c],image,frame));
    return frame;
  }
  const api={frameIndex,validate,loadFrame,drawFrame};
  if (typeof module!=='undefined' && module.exports) module.exports=api;
  if (typeof document==='undefined') return;
  global.DanceMotionSequence=api;
  const view=validate(JSON.parse(document.getElementById('sequence-data').textContent));
  const status=document.getElementById('status'), play=document.getElementById('play');
  const scrub=document.getElementById('scrub'), speed=document.getElementById('speed');
  const overlay=document.getElementById('overlay'), loop=document.getElementById('loop');
  const canvases=view.cameras.map((_,c)=>document.getElementById('view-'+c));
  const cache=new Map();  // At most three complete quartets, plus one in-flight load.
  let cursor=-1,wanted=0,epoch=0,busy=false,failed=false,playing=false,origin=null,startIndex=0,pending=0;
  function pause(cancelRequested) {
    playing=false;origin=null;
    if (pending) cancelAnimationFrame(pending);
    pending=0;play.textContent='Play';
    if(cancelRequested){epoch++;wanted=Math.max(0,cursor);}
  }
  function paint(index,decoded) {
    const frame=drawFrame(view,decoded,index,(c,bitmap,image)=>{
      const canvas=canvases[c],ctx=canvas.getContext('2d');
      ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(bitmap,0,0);
      if(overlay.checked){
        ctx.lineWidth=1.1;ctx.strokeStyle='#00e9ea';ctx.fillStyle='#ffcf39';
        image.people.forEach(person=>{
          if(view.recording_instances){
            const p=person.joints.pelvis.pixel_xy;
            ctx.save();ctx.font='14px system-ui';ctx.lineWidth=3;ctx.strokeStyle='#111';ctx.fillStyle='#fff';
            ctx.strokeText(person.id,p[0]+6,p[1]-6);ctx.fillText(person.id,p[0]+6,p[1]-6);ctx.restore();
          }
          view.edges.forEach(([a,b])=>{
            const p=person.joints[a].pixel_xy,q=person.joints[b].pixel_xy;
            ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke();
          });
          Object.values(person.joints).forEach(j=>{ctx.beginPath();ctx.arc(...j.pixel_xy,1.6,0,Math.PI*2);ctx.fill();});
        });
      }
      document.getElementById('raw-'+c).href=image.filename;
    });
    cursor=index;scrub.value=String(index);
    status.textContent=`Sample ${index+1}/${view.frames.length} | source frame ${frame.source_frame}`+
      ` | recorded t=${frame.source_time_seconds.toPrecision(17)} s`+` | presentation t=${(index/view.fps).toFixed(2)} s`;
  }
  async function pump() {
    if(busy||failed)return;
    busy=true;
    try{
      while(!failed && cursor!==wanted){
        const target=wanted,ticket=epoch;
        let decoded=cache.get(target);
        if(!decoded){
          decoded=await loadFrame(view,target,async image=>{
            const bitmap=new Image();bitmap.src=image.filename;await bitmap.decode();
            if(bitmap.naturalWidth!==view.width||bitmap.naturalHeight!==view.height)throw new Error('Wrong PNG size');
            return bitmap;
          });
          cache.set(target,decoded);
          while(cache.size>3)cache.delete(cache.keys().next().value);
        }
        if(ticket!==epoch)continue; // Discard an obsolete user seek, never publish half a sample.
        paint(target,decoded);
        document.querySelectorAll('[data-control]').forEach(e=>{e.disabled=false;});
      }
    }catch(error){
      failed=true;pause(false);
      document.querySelectorAll('[data-control]').forEach(e=>{e.disabled=true;});
      status.textContent='PREVIEW STOP: '+error.message+'. The last complete quartet is retained; no missing frames are inferred.';
    }finally{busy=false;}
  }
  function seek(index){pause(false);epoch++;wanted=index;pump();}
  function tick(now){
    pending=0;if(!playing||failed)return;
    if(origin===null)origin=now;
    const elapsed=now-origin,n=view.frames.length,s=Number(speed.value);
    wanted=frameIndex(elapsed,view.fps,s,n,startIndex);pump();
    if(elapsed>=(n-startIndex)/view.fps/s*1000){
      if(!loop.checked){pause(false);return;}
      startIndex=0;origin=now;epoch++;wanted=0;pump();
    }
    pending=requestAnimationFrame(tick);
  }
  play.onclick=()=>{
    if(playing){pause(true);return;}
    playing=true;epoch++;startIndex=cursor===view.frames.length-1?0:Math.max(0,cursor);
    wanted=startIndex;origin=null;play.textContent='Pause';pump();pending=requestAnimationFrame(tick);
  };
  scrub.oninput=()=>seek(Number(scrub.value));
  document.getElementById('previous').onclick=()=>seek(Math.max(0,cursor-1));
  document.getElementById('next').onclick=()=>seek(Math.min(view.frames.length-1,cursor+1));
  overlay.onchange=()=>{if(cache.has(cursor))paint(cursor,cache.get(cursor));};
  speed.onchange=()=>pause(true);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause(true);});
  pump();
})(typeof globalThis==='undefined'?this:globalThis);
