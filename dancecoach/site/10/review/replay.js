import {highestSampledHold} from '../../9/live/sampled-hold.js';
import {pairReview} from './pair-review.js';
import {appendWristSpacing} from '../../9/live/wrist-spacing.js';
import {insideGap,addGapReplay} from '../../9/live/gap-replay.js';
// Keep gaps between possible sample times when separate frames could be the peak.
export function mergeTimeRanges(bounds){
  const merged=[];
  for(const [low,high] of [...bounds].sort((a,b)=>a[0]-b[0])){
    const last=merged.at(-1);
    if(last && low<=last[1])last[1]=Math.max(last[1],high);
    else merged.push([low,high]);
  }
  return merged;
}
export function formatTimeRanges(ranges){
  return ranges.map(([low,high])=>(low/1000).toFixed(3)+' to '+(high/1000).toFixed(3)+' s').join(', ');
}
export function savedPeakFrames(e,criterion){
    const legacy=e.peak_frames===undefined;
    const frames=legacy?[e.peak_frame]:e.peak_frames;
    if(!Array.isArray(frames) || frames[0]!==e.peak_frame || frames.length>e.measurable ||
       frames.some((n,j)=>!Number.isInteger(n) || n<e.first_frame || n>e.last_frame || (j && n<=frames[j-1])))return null;
    const bounded=criterion?.sample_error!=null;
    const candidates=bounded?e.possible_peak_frames:frames;
    if(bounded && (!Number.isFinite(criterion.sample_error) || criterion.sample_error<0 ||
       !Array.isArray(candidates) || candidates.length>e.measurable ||
       !frames.every(n=>candidates.includes(n)) || candidates.some((n,j)=>!Number.isInteger(n) ||
       n<e.first_frame || n>e.last_frame || (j && n<=candidates[j-1]))))return null;
    return {legacy,frames,bounded,candidates};
}
function longestAboveShoulder(samples){
  let start=0,best=null;
  for(const [end,f] of samples.entries()){
    if(f.timeBasis!=='phone sampling' || !Number.isFinite(f.draw_ms) || !Number.isFinite(f.level) || f.level<=0){
      start=end+1;
      continue;
    }
    const prior=samples[end-1];
    if(end>start && (f.seq!==prior.seq+1 || f.draw_ms<=prior.draw_ms || f.draw_ms-prior.draw_ms>400 ||
        f.cameraSource!==prior.cameraSource || f.imageOrientation!==prior.imageOrientation))start=end;
    const span=f.draw_ms-samples[start].draw_ms;
    if(end-start>=2 && (!best || span>best.span))best={start,end,span};
  }
  return best;
}
function savedLatePair(receipt,frames,primaryRows,companionRows,camera){
  const paired=frames.filter(f=>f.companion);
  const timed=paired.filter(f=>Number.isFinite(f.companion.after_end_ms) && f.companion.after_end_ms>=0);
  const late=timed.filter(f=>f.companion.after_end_ms>0);
  if(!late.length || receipt.camera!==3-camera || receipt.after_mark!==late.length ||
     receipt.timed_pairs!==timed.length || receipt.paired_samples!==paired.length)return null;
  const first=late.reduce((a,b)=>a.companion.after_end_ms<=b.companion.after_end_ms?a:b);
  const o=first.companion;
  if(first.frame!==receipt.primary_frame || o.frame!==receipt.companion_frame ||
     !Number.isFinite(receipt.received_after_mark_ms) ||
     Math.abs(o.after_end_ms-receipt.received_after_mark_ms)>.051 || o.gap_ms!==receipt.sampling_offset_ms)return null;
  const a=primaryRows.filter(r=>r.frame===first.frame),b=companionRows.filter(r=>r.frame===o.frame);
  if(a.length!==1 || b.length!==1 || ![a[0].draw_ms,b[0].draw_ms,a[0].clock_error_ms,b[0].clock_error_ms].every(
    n=>Number.isFinite(n) && n>=0) || Math.abs(b[0].draw_ms-a[0].draw_ms-o.gap_ms)>.001 ||
    a[0].clock_error_ms+b[0].clock_error_ms!==o.error_ms || Math.abs(o.gap_ms)+o.error_ms>250)return null;
  return first;
}
export function decodeLocalJpeg(data){
  const bytes=Uint8Array.from(atob(data.split(',')[1]),c=>c.charCodeAt(0));
  return createImageBitmap(new Blob([bytes],{type:'image/jpeg'}));
}
// Display local JPEG evidence after the review has been matched to the room and turn.
export function showSavedReplay(parent,review,turn,timingRows,otherRows=[],onCue=null,reference=null){
  const media=review.replay_media;

  function imageSource(camera,frame,key){
    if(key!==camera+'/'+frame)return null;
    const data=media.images?.[key];
    return typeof data==='string' && /^data:image\/jpeg;base64,[A-Za-z0-9+/]+=*$/.test(data)?data:null;
  }
  const selected=new Map();
  for(const event of review.intervals??[]){

    const cited=turn===null || turn.evidence?.some(e=>e.interval===event.id && e.first_frame===event.first_frame && e.last_frame===event.last_frame);
    let hold=null,raised=null;
    const samples=event.wrist_samples;
    if(cited && event.camera===turn?.camera && !event.reviewer_disputed_wrist &&
       !['different','uncertain'].includes(review.performer_reviews?.at(-1)) &&
       Array.isArray(samples) && samples.length>0 && samples.length<=120 &&
       samples[0]?.seq===event.first_frame && samples.at(-1)?.seq===event.last_frame &&
       samples.every((f,i)=>Number.isInteger(f?.seq) && (!i || f.seq>samples[i-1].seq) &&
         (f.timeBasis!=='phone sampling' || timingRows.filter(r=>r.frame===f.seq && r.draw_ms===f.draw_ms).length===1))){
      hold=highestSampledHold(samples,'level');
      if(turn.producer?.answer_method==='sampled time above shoulder' && event.raised_wrist_run){
        const run=longestAboveShoulder(samples),saved=event.raised_wrist_run;
        if(samples.length===event.samples && run && samples[run.start].seq===saved.first_frame &&
           samples[run.end].seq===saved.last_frame && Math.abs(run.span-saved.span_ms)<0.000001)raised=run;
      }
      const info=document.createElement('p');
      info.textContent=event.id+' · '+(hold?'Sampled wrist hold, frames '+samples[hold.start].seq+'–'+samples[hold.end].seq+
        ' · '+(hold.span/1000).toFixed(3)+' s · minimum '+hold.level.toFixed(3)+
        (review.criterion?.unit==='arm_lengths'?' projected arm lengths':'% of image height')+
        ' relative to shoulder. Wrist position between samples is unknown.':'Insufficient consecutive timed wrist measurements for a 0.40 s hold.');
      parent.append(info);
    }
    if(cited && turn?.producer?.answer_method==='sampled time above shoulder' && event.raised_wrist_run){
      const note=document.createElement('p');
      note.textContent=raised?'Duration citation · '+event.id+' · camera '+event.camera+' · frames '+
        samples[raised.start].seq+'–'+samples[raised.end].seq+' · '+(raised.span/1000).toFixed(3)+' s above shoulder in the image.':
        'The saved wrist measurements and room timing could not confirm this duration citation.';
      parent.append(note);
    }
    if(!media)continue;
    const interval=media.intervals?.[event.id],frames=interval?.frames;
    if(!cited || media.format!=='dancecoach-review-jpeg-v1' || !Array.isArray(frames) || !frames.length ||
       frames.length>120 || interval.camera!==event.camera || event.camera!==review.timing.camera ||
       frames[0].frame!==event.first_frame || frames.at(-1).frame!==event.last_frame ||
       frames.some((f,i)=>!Number.isInteger(f.frame) || !Number.isFinite(f.time_s) ||
         (i && (f.frame<=frames[i-1].frame || f.time_s<frames[i-1].time_s)) ||
         !imageSource(event.camera,f.frame,f.image) ||
         (f.companion && (f.companion.camera!==3-event.camera || !Number.isInteger(f.companion.frame) ||
           !imageSource(f.companion.camera,f.companion.frame,f.companion.image))))){
      const error=document.createElement('p');
      error.textContent='The saved images for this citation could not be verified against its frame references.';
      parent.append(error);continue;
    }
    const selection=review.view_review_frames;
    if(selection?.camera===event.camera && event.reviewer_framing_frame===selection[event.id]){
      const frame=frames.find(f=>f.frame===selection[event.id]);
      if(frame)selected.set(event.id,frame);
    }
    const panel=document.createElement('section');
    panel.className='saved-phrase';
    panel.dataset.interval=event.id;
    const title=document.createElement('h3');
    title.textContent='Saved '+event.id+' camera images';
    const scrub=document.createElement('input');
    scrub.type='range';scrub.min=0;scrub.max=frames.length-1;scrub.value=0;
    scrub.setAttribute('aria-label','Select '+event.id+' snapshot');
    const play=document.createElement('button'), peak=document.createElement('button');
    const companion=event.companion_view;
    const measured=companion?.first_complementary;
    const armLengths=review.criterion?.unit==='arm_lengths';
    const value=armLengths?measured?.arm_rise:measured?.height;
    const companionIndex=measured?.pose_count===1 && Number.isFinite(value) && companion.complementary_pairs>0 ?
      frames.findIndex(f=>f.frame===measured.primary_frame && f.companion?.camera===companion.camera &&
        f.companion?.frame===measured.frame && f.companion.gap_ms===measured.gap_ms &&
        f.companion.error_ms===measured.error_ms) : -1;
    const inspectCompanion=document.createElement('button');
    inspectCompanion.hidden=companionIndex<0;
    inspectCompanion.textContent='Inspect wrist measured only in camera '+(3-event.camera);
    inspectCompanion.onclick=()=>{stop();draw(companionIndex);};
    const caption=document.createElement('p');
    const images=[0,1].map(()=>document.createElement('canvas'));
    const cue=document.createElement('details'),label=document.createElement('summary');
    label.textContent='Locate a visible cue';
    const instruction=document.createElement('p'),before=document.createElement('button'),after=document.createElement('button');
    const finding=document.createElement('p');
    instruction.textContent='Scrub the primary camera. Select a frame before the cue appears, then the first later sample where you see it.';
    before.textContent='Mark cue absent';after.textContent='Mark cue visible';
    cue.append(label,instruction,before,after,finding);
    let absent=null;
    let generation=0;
    let timer=null;
    function stop(){clearTimeout(timer);timer=null;play.textContent='Play '+event.id;}
    const pairedReview=pairReview(review,event,timingRows,otherRows,stop,async frame=>{
      const i=frames.findIndex(f=>f.frame===frame);
      if(i<0)throw Error('Frame unavailable');
      stop();await draw(i);
    });
    async function draw(i){
      pairedReview.select(null);
      const token=++generation;
      before.disabled=after.disabled=true;
      scrub.value=i;
      const f=frames[i],o=f.companion;
      const primary='Camera '+event.camera+' frame '+f.frame;
      const bitmaps=[];
      try{
        for(const key of o?[f.image,o.image]:[f.image]){
          bitmaps.push(await decodeLocalJpeg(media.images[key]));
          if(token!==generation)return;
        }
        bitmaps.forEach((bitmap,k)=>{
          const canvas=images[k];
          canvas.width=bitmap.width;canvas.height=bitmap.height;
          canvas.getContext('2d').drawImage(bitmap,0,0);
          canvas.setAttribute('aria-label',k?'Camera '+o.camera+' frame '+o.frame:primary);
        });
        images[1].hidden=!o;
        pairedReview.select(f);
        before.disabled=false;after.disabled=absent===null || i<=absent;
        caption.textContent=primary+' · '+f.time_s.toFixed(2)+' s after mark ('+f.time_basis+')';
        const peakHeight=armLengths?event.projected_arm_lengths_at_peak:event.peak_percent_image_height;
        if(f.frame===event.peak_frame && !event.reviewer_disputed_wrist && Number.isFinite(peakHeight)){
          const units=armLengths?' projected arm lengths':'% of image height';
          caption.textContent+=' · Sampled wrist peak '+Math.abs(peakHeight).toFixed(3)+units+
            (peakHeight<0?' below':' above')+' the shoulder';
        }
        if(reference?.camera===event.camera){
          const matches=timingRows.filter(row=>row.frame===f.frame);
          const sample=matches.length===1?matches[0]:null;
          const mark=reference.marks?.find(m=>m.boundary===event.id+' start');
          const tap=reference.phrases?.[event.id]?.cue_mark;
          for(const [label,anchor] of [['phone start mark',mark],['phone cue tap',tap]]){
            if(!Number.isFinite(sample?.draw_ms) || !Number.isFinite(anchor?.room_ms))continue;
            const offset=sample.draw_ms-anchor.room_ms;
            caption.textContent+=' · '+(Math.abs(offset)/1000).toFixed(3)+' s '+(offset<0?'before ':'after ')+label;
            if([sample.clock_error_ms,anchor.clock_error_ms].every(n=>Number.isFinite(n) && n>=0))
              caption.textContent+=' (clock bound ±'+Math.ceil(sample.clock_error_ms+anchor.clock_error_ms)+' ms)';
          }
        }
        const gap=frames[i+1]?.time_s-f.time_s;
        if(gap>1.5)caption.textContent+=' · '+gap.toFixed(2)+' s until the next recorded camera sample';
        if(o)caption.textContent+=' · Camera '+o.camera+' frame '+o.frame+' · sampling offset '+Math.round(o.gap_ms)+' ms (±'+Math.ceil(o.error_ms)+' ms)';
        if(Number.isFinite(o?.after_end_ms) && o.after_end_ms>0)caption.textContent+=' · companion received '+Math.round(o.after_end_ms)+' ms after the end mark';
        if(i===companionIndex)caption.textContent+=' · First pair with the selected wrist measurement only in camera '+
          companion.camera+' · '+Math.abs(value).toFixed(3)+(armLengths?' projected arm lengths':' percentage points of image height')+
          (value<0?' below':' above')+' the shoulder in that view.';
      }catch{
        if(token===generation){
          stop();caption.textContent=primary+' · JPEG decoding failed.';
          for(const canvas of images){canvas.width=0;canvas.removeAttribute('aria-label');}
        }
      }finally{for(const bitmap of bitmaps)bitmap.close();}
    }
    function advance(i,last=frames.length-1){
      if(!panel.isConnected){stop();return;}
      draw(i);
      if(i>=last){stop();return;}
      timer=setTimeout(()=>advance(i+1,last),1000*(frames[i+1].time_s-frames[i].time_s));
    }
    play.onclick=()=>{
      if(timer!==null){stop();return;}
      play.textContent='Pause '+event.id;
      advance(+scrub.value===frames.length-1?0:+scrub.value);
    };
    scrub.oninput=()=>{stop();draw(+scrub.value);};
    const index=frames.findIndex(f=>f.frame===event.peak_frame);
    peak.hidden=index<0;peak.textContent='Inspect '+event.id+' peak';
    panel.addEventListener('replay-interval',()=>{
      stop();
      play.textContent='Pause '+event.id;
      advance(0);
      panel.scrollIntoView({block:'start'});
    });
    panel.addEventListener('inspect-frame',e=>{
      const i=frames.findIndex(f=>f.frame===e.detail);
      if(i>=0){stop();draw(i);panel.scrollIntoView({block:'start'});}
    });
    peak.onclick=()=>{stop();draw(index);};
    const peakPicker=document.createElement('label'), options=document.createElement('select');
    peakPicker.textContent='Inspect another sampled peak ';
    const saved=savedPeakFrames(event,review.criterion);
    const tied=new Set(saved?.frames??[]);
    const possible=new Set(saved?.candidates??[]);
    const candidates=frames.filter(f=>possible.has(f.frame));
    const complete=saved && candidates.length===possible.size;
    options.add(new Option('Choose frame',''));
    for(const f of candidates){
      const measured=f.frame===event.peak_frame || tied.has(f.frame);
      options.add(new Option('Frame '+f.frame+(measured?' · measured peak':' · within height error'),String(f.frame)));
    }
    options.onchange=()=>{
      if(!options.value)return;
      stop();draw(frames.findIndex(f=>f.frame===Number(options.value)));options.value='';
    };
    peakPicker.append(options);
    peakPicker.hidden=!complete || index<0 || candidates.length<2;

    before.onclick=()=>{
      onCue?.(event.id,null);
      stop();absent=+scrub.value;after.disabled=true;
      finding.textContent='Cue absent at camera '+event.camera+' frame '+frames[absent].frame+'. Select a later sample.';
    };
    after.onclick=()=>{
      stop();
      onCue?.(event.id,null);
      const last=frames[absent].frame,first=frames[+scrub.value].frame;
      finding.textContent='Reviewer marked the cue absent at frame '+last+' and visible at frame '+first+' in camera '+event.camera+'.';
      const times=[last,first,event.peak_frame].map(frame=>{
        const rows=timingRows.filter(r=>r.frame===frame);
        return rows.length===1?rows[0]:null;
      });
      if(!times.every(r=>r && Number.isFinite(r.draw_ms) && Number.isFinite(r.clock_error_ms) && r.clock_error_ms>=0)
        || times[0].draw_ms>=times[1].draw_ms){
        finding.textContent+=' The camera timing record cannot bound the offset to the sampled wrist peak.';
        return;
      }
      const [a,b,p]=times;
      const low=p.frame===b.frame?0:p.draw_ms-b.draw_ms-p.clock_error_ms-b.clock_error_ms;
      const high=p.frame===a.frame?0:p.draw_ms-a.draw_ms+p.clock_error_ms+a.clock_error_ms;
      finding.textContent+=' First sampled wrist maximum (frame '+p.frame+') minus cue onset ranges from '+
        (low/1000).toFixed(3)+' to '+(high/1000).toFixed(3)+' s in camera sampling time, including clock bounds.';
      if(!complete){
        finding.textContent+=' The saved record cannot establish the full set of peak candidates.';
        return;
      }
      const bounds=[];
      if(candidates.length>1){
        for(const candidate of candidates){
          const matches=timingRows.filter(r=>r.frame===candidate.frame);
          const sample=matches[0];
          if(matches.length!==1 || !Number.isFinite(sample.draw_ms) ||
             !Number.isFinite(sample.clock_error_ms) || sample.clock_error_ms<0){
            finding.textContent+=' Timing is incomplete for the other peak candidates.';
            return;
          }
          bounds.push([sample.frame===b.frame?0:sample.draw_ms-b.draw_ms-sample.clock_error_ms-b.clock_error_ms,
                       sample.frame===a.frame?0:sample.draw_ms-a.draw_ms+sample.clock_error_ms+a.clock_error_ms]);
        }
        finding.textContent+=' Across '+candidates.length+' saved peak candidates the earliest and latest offsets are '+
          (Math.min(...bounds.map(v=>v[0]))/1000).toFixed(3)+' and '+
          (Math.max(...bounds.map(v=>v[1]))/1000).toFixed(3)+' s.';
      }else bounds.push([low,high]);
      const ranges=mergeTimeRanges(bounds);
      if(ranges.length>1){
        finding.textContent+=' Separate candidate windows relative to the visible cue: '+formatTimeRanges(ranges)+'.';
      }
      onCue?.(event.id,{ranges,low:ranges[0][0],high:ranges.at(-1)[1],
        absent_ms:a.draw_ms,visible_ms:b.draw_ms,absent_frame:last,visible_frame:first});
    };
    panel.append(title);
    if(event.companion_receipt?.after_mark>0){
      const match=savedLatePair(event.companion_receipt,frames,timingRows,otherRows,event.camera);
      if(match){
        const inspect=document.createElement('button');
        inspect.textContent='Inspect late arrival · camera '+match.companion.camera+' frame '+match.companion.frame;
        inspect.onclick=()=>{stop();draw(frames.indexOf(match));};
        panel.append(inspect);
      }else{
        const warning=document.createElement('p');
        warning.textContent='The saved timing and images could not confirm the late-arrival citation.';
        panel.append(warning);
      }
    }
    for(const [run,label] of [[raised,' above shoulder'],[hold,' sampled hold']]){
      if(!run)continue;
      const window=samples.slice(run.start,run.end+1);
      const first=frames.findIndex(f=>f.frame===window[0].seq);
      if(first>=0 && window.every((f,j)=>frames[first+j]?.frame===f.seq && frames[first+j].wrist_measured===true)){
        const button=document.createElement('button');
        button.textContent='Replay '+event.id+label;
        button.onclick=()=>{stop();play.textContent='Pause '+event.id;advance(first,first+window.length-1);};
        panel.append(button);
      }
    }
    panel.append(play,peak,inspectCompanion,peakPicker,scrub,caption,...images,pairedReview.panel,pairedReview.importer,cue);parent.append(panel);
    if(!event.reviewer_disputed_wrist && frames.length===event.samples && frames.every(f=>typeof f.wrist_measured==='boolean' &&
        ['phone sampling','laptop retrieval'].includes(f.time_basis))){
      const valid=frames.filter(f=>f.wrist_measured);
      if(valid.length===event.measurable && valid.some(f=>f.frame===event.peak_frame)){
        appendWristSpacing(panel,event.id,event.camera,
          frames.map(f=>({seq:f.frame,time:f.time_s,timeBasis:f.time_basis,measured:f.wrist_measured})),
          seq=>{stop();draw(frames.findIndex(f=>f.frame===seq));});
      }
    }
    const primaryTimes=new Map(timingRows.map(r=>[r.frame,r]));
    const otherTimes=new Map(otherRows.map(r=>[r.frame,r]));
    for(const gap of Array.isArray(interval.gaps)?interval.gaps:[]){
      const i=frames.findIndex(f=>f.frame===gap?.first);
      if(i<0 || frames[i+1]?.frame!==gap.last || !Array.isArray(gap.frames) || !gap.frames.length ||
        gap.frames.length>120 || !gap.frames.every((f,j)=>{
          const r=otherTimes.get(f?.frame);
          return r && f.draw_ms===r.draw_ms && f.clock_error_ms===r.clock_error_ms &&
            insideGap(primaryTimes.get(gap.first),primaryTimes.get(gap.last),r) &&
            (!j || (gap.frames[j-1].frame<f.frame && gap.frames[j-1].draw_ms<=f.draw_ms)) &&
            imageSource(3-event.camera,f.frame,f.image);
        }))continue;
      addGapReplay(panel,3-event.camera,gap,f=>{
        const bytes=Uint8Array.from(atob(media.images[f.image].split(',')[1]),c=>c.charCodeAt(0));
        return new Blob([bytes],{type:'image/jpeg'});
      });
    }
    stop();draw(0);
  }
  if(!selected.has('original') || !selected.has('retry'))return;
  const details=document.createElement('details'),label=document.createElement('summary');
  label.textContent='Inspect the saved framing judgment';
  details.className='wrist-review';details.append(label);
  const camera=review.view_review_frames.camera;
  details.ontoggle=async()=>{
    if(!details.open || details.childElementCount>1)return;
    for(const kind of ['original','retry']){
      const frame=selected.get(kind),figure=document.createElement('figure');
      const caption=document.createElement('figcaption'),canvas=document.createElement('canvas');
      const description=kind+' · camera '+camera+' · frame '+frame.frame;
      caption.textContent=description;
      canvas.setAttribute('aria-label',description);
      canvas.hidden=true;figure.append(caption,canvas);details.append(figure);
      try{
        const bitmap=await decodeLocalJpeg(media.images[frame.image]);
        try{
          canvas.width=bitmap.width;canvas.height=bitmap.height;
          canvas.getContext('2d').drawImage(bitmap,0,0);canvas.hidden=false;
        }finally{bitmap.close();}
      }catch{caption.textContent+=' · JPEG decoding failed.';}
    }
  };
  // Keep the comparison alongside the review, before the individual phrase players.
  parent.insertBefore(details,parent.querySelector('.saved-phrase'));
}
