import {pairCameraSamples} from '../../9/live/pair-camera-samples.js';
import {cameraFreshness} from '../../9/live/camera-freshness.js';
import {decodeLocalJpeg,showSavedReplay,savedPeakFrames,mergeTimeRanges,formatTimeRanges} from './replay.js';
const el = id => document.getElementById(id);
let loaded, revision = 0;

function line(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
}
function ratingKeys(review){
  return ['evidence',review.review_kind==='unsupported_measurement'?'abstention':'change','wording'];
}

function reviewedTurn(timing,reference,teacher){
  const stamp=teacher?.timing;
  if(teacher.protocol!==timing.protocol || stamp?.room_id!==timing.room_id || ![1,2].includes(stamp.camera) || (reference && stamp.camera!==reference.camera))
    throw Error('Choose a teacher review from the same rehearsal and camera.');
  const labels=['yes','no','uncertain'];
  if(typeof teacher.answer!=='string' || typeof teacher.question!=='string' ||
     !ratingKeys(teacher).every(k=>labels.includes(teacher.ratings?.[k])))
    throw Error('The answer review is incomplete.');
  const matches=[];
  timing.phrase_questions.forEach((q,i)=>{
    if(q.camera!==stamp.camera || q.status!=='answered')return;
    if(stamp.turn_id || q.turn_id){
      if(stamp.turn_id && q.turn_id===stamp.turn_id)matches.push(i);
      return;
    }
    // Older exports share the cited frame numbers and evidence ages in both records.
    const keys=['interval','first_frame','last_frame','age_at_server_question_ms','age_at_server_answer_ms'];
    const refs=stamp.evidence;
    if(Array.isArray(refs) && refs.length && q.evidence?.length===refs.length &&
       refs.some(e=>Number.isFinite(e.age_at_server_question_ms) && Number.isFinite(e.age_at_server_answer_ms)) &&
       refs.every((e,j)=>keys.every(k=>e[k]===q.evidence[j][k])))matches.push(i);
  });
  if(matches.length!==1)throw Error('The timing export does not identify one matching reviewed answer.');
  const turn=timing.phrase_questions[matches[0]];
  if(hasDialogue(turn) && (turn.dialogue.question!==teacher.question || turn.dialogue.answer!==teacher.answer))
    throw Error('The reviewed question or answer differs from the saved conversation.');
  if(timing.rehearsal_criterion){
    for(const [key,value] of Object.entries(timing.rehearsal_criterion)){
      if(teacher.criterion?.[key]!==value)
        throw Error('The teacher review differs from the wrist criterion saved at setup.');
    }
  }
  const citations=turn.evidence;
  if(Array.isArray(teacher.intervals) && Array.isArray(citations)){
    const remaining=citations.slice();
    for(const interval of teacher.intervals){
      const index=remaining.findIndex(e=>e.interval===interval?.id && e.first_frame===interval.first_frame &&
        e.last_frame===interval.last_frame && (interval.camera==null || interval.camera===turn.camera));
      if(index<0)throw Error('The reviewed intervals differ from the saved answer citations.');
      remaining.splice(index,1);
    }
    if(remaining.length)throw Error('The reviewed intervals differ from the saved answer citations.');
  }
  const recorded=turn.performer_status;
  if(recorded && Array.isArray(teacher.performer_reviews) &&
     (teacher.performer_reviews.at(-1)??'unreviewed')!==recorded)
    throw Error('The dancer identification in the teacher review differs from the one recorded for this answer.');
  return matches[0];
}
function reviewOutcome(review){
  if(!review)return 'Awaiting review';
  const ratings=ratingKeys(review).map(key=>review.ratings[key]);
  if(ratings.includes('no'))return 'Needs revision';
  return ratings.includes('uncertain')?'Cannot judge':'Accepted';
}

function showTeacherCoverage(result,timing,camera,reviews){
  const counts=new Map();
  let answered=0, other=0;
  timing.phrase_questions.forEach((question,i)=>{
    if(question.camera!==camera)return;
    if(question.status!=='answered'){
      other++;
      return;
    }
    answered++;
    const outcome=reviewOutcome(reviews.get(i));
    counts.set(outcome,(counts.get(outcome)??0)+1);
  });
  line(result,'h2','Teacher review coverage · camera '+camera);
  line(result,'p',reviews.size+' of '+answered+' answers have a loaded review. '+'Questions without a completed answer · '+other+'.');
  const unsupported=[...reviews.values()].filter(r=>r.review_kind==='unsupported_measurement');
  if(unsupported.length){
    const accepted=unsupported.filter(r=>reviewOutcome(r)==='Accepted').length;
    line(result,'p','Unsupported measurement answers accepted by reviewer · '+accepted+' of '+unsupported.length+' reviewed.');
  }
  line(result,'p',['Accepted','Needs revision','Cannot judge','Awaiting review'].map(label=>
    label+' '+(counts.get(label)??0)).join(' · '));
}

function showWristImages(result,wrist){
  if(!Array.isArray(wrist.camera_images) || wrist.camera_images.length!==2)return;
  const pair=document.createElement('details');
  pair.className='wrist-review';
  line(pair,'summary','Inspect camera frames '+wrist.frames.join(' / '));
  wrist.camera_images.forEach(async (jpeg,i)=>{
    if(typeof jpeg!=='string' || !/^data:image\/jpeg;base64,\/9j\/[a-zA-Z0-9+/]*={0,2}$/.test(jpeg))return;
    const figure=document.createElement('figure'),canvas=document.createElement('canvas');
    const label='Camera '+(i+1)+' · frame '+wrist.frames[i];
    canvas.setAttribute('aria-label',label);
    figure.append(canvas);
    line(figure,'figcaption',label+' · yellow ring: original wrist'+(wrist.repeat?' · cyan cross: repeat':''));
    pair.append(figure);
    try{
      const img=await decodeLocalJpeg(jpeg);
      canvas.width=img.width;canvas.height=img.height;
      const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);img.close();ctx.lineWidth=2;
      [wrist.points?.[i],wrist.repeat?.points?.[i]].forEach((p,j)=>{
        if(!Array.isArray(p) || p.length!==2 || !p.every(v=>Number.isFinite(v) && v>=0 && v<=1))return;
        const x=p[0]*canvas.width,y=p[1]*canvas.height;
        ctx.beginPath();ctx.strokeStyle=j?'cyan':'yellow';
        if(j){ctx.moveTo(x-5,y);ctx.lineTo(x+5,y);ctx.moveTo(x,y-5);ctx.lineTo(x,y+5);}
        else ctx.arc(x,y,6,0,2*Math.PI);
        ctx.stroke();
      });
    }catch{canvas.replaceWith('Camera image could not be decoded.');}
  });
  if(pair.querySelector('figure'))result.append(pair);
}

function showCameraCoverage(result,timing){
  const timed=timing.observations.map(rows=>rows.filter(row=>
    Number.isFinite(row.draw_ms) && Number.isFinite(row.clock_error_ms) && row.clock_error_ms>=0));
  for(const [i,rows] of timed.entries()){
    const other=timed[1-i];
    const planned=[1,2].includes(timing.planned_camera_count) && i<timing.planned_camera_count;
    const incoming=timing.incoming_at_export?.[i]??timing.camera_summary?.[i]?.server_sequence_through;
    if(planned && !rows.length){
      line(result,'p','Camera '+(i+1)+' was planned. '+(incoming===0?'The room received zero frames.':'No retained snapshots have a sampling time and clock bound.')+' Freshness is unverified.');
    }
    let largest=null;
    for(let n=1;n<rows.length;n++){
      const left=rows[n-1],right=rows[n];
      const from=left.draw_ms+left.clock_error_ms,to=right.draw_ms-right.clock_error_ms;
      if(to-from>1500 && (!largest || to-from>largest.duration)){
        largest={left,right,from,to,duration:to-from};
      }
    }
    if(largest){
      const {left,right,from,to,duration}=largest;
      const inside=other.filter(f=>f.draw_ms-f.clock_error_ms>from && f.draw_ms+f.clock_error_ms<to);
      line(result,'p','Camera '+(i+1)+' · longest gap between retained timed samples was at least '+
        (duration/1000).toFixed(2)+' s, frames '+left.frame+'–'+right.frame+'. Camera '+(2-i)+
        ' had '+inside.length+' timed snapshots strictly inside that gap.');
    }
    const last=rows.at(-1);
    if(!last || incoming!==last.frame)continue;
    const after=other.filter(f=>f.draw_ms-f.clock_error_ms>last.draw_ms+last.clock_error_ms);
    const latest=after.reduce((max,f)=>Math.max(max,f.draw_ms-f.clock_error_ms),-Infinity);
    const tail=latest-last.draw_ms-last.clock_error_ms;
    if(tail>1500){
      line(result,'p','After camera '+(i+1)+'’s final received frame '+last.frame+', camera '+(2-i)+
        ' supplied '+after.length+' later timed snapshots spanning at least '+(tail/1000).toFixed(2)+' s from that final frame.');
    }
  }
}

function showPairedWristCoverage(result,timing){
  const wrist=timing.rehearsal_wrist;
  if(timing.planned_camera_count!==2 || !['left','right'].includes(wrist) ||
     !timing.observations.some(rows=>rows.some(row=>Object.hasOwn(row,'wrist_measurable'))))return;
  const counts=[0,0,0,0];
  let example=null,unknown=0,matched=0;
  for(const [a,b] of pairCameraSamples(...timing.observations)){
    matched++;
    if([a,b].some(r=>typeof r.wrist_measurable!=='boolean')){
      unknown++;
      continue;
    }
    const mask=Number(a.wrist_measurable)+2*Number(b.wrist_measurable);
    counts[mask]++;
    if(!example && (mask===1 || mask===2))example={a,b,mask};
  }
  line(result,'p','Paired '+wrist+' wrist measurements (browser samples within 250 ms including clock uncertainty): '+
    counts[3]+' both cameras, '+counts[1]+' camera 1 only, '+counts[2]+' camera 2 only, '+counts[0]+' neither. '+
    unknown+' pairs lacked an analysis result. Unpaired snapshots: camera 1, '+(timing.observations[0].length-matched)+
    '; camera 2, '+(timing.observations[1].length-matched)+'.');
  if(example){
    const {a,b,mask}=example;
    const bound=Math.ceil(Math.abs(a.draw_ms-b.draw_ms)+a.clock_error_ms+b.clock_error_ms);
    line(result,'p','Camera 1 frame '+a.frame+' and camera 2 frame '+b.frame+' were sampled at most '+bound+
      ' ms apart. Only camera '+mask+' supplied the wrist measurement. Dancer identity and accuracy require separate review.');
  }
}

function showRoomTiming(result,timing) {
  const plan=timing.rehearsal_criterion;
  if(plan){
    const unit=plan.unit==='arm_lengths'?'projected arm lengths':'percentage points of image height';
    line(result,'h2','Requested change at setup');
    line(result,'p','Raise the '+plan.side+' wrist by at least '+plan.minimum+' '+unit+'.');
    if(plan.phrase)line(result,'p',plan.phrase);
    if(plan.timing_cue)line(result,'p','Timing cue · '+plan.timing_cue);
    line(result,'p',Number.isFinite(plan.uncertainty)?'Difference uncertainty · ±'+plan.uncertainty+' '+unit:'Difference uncertainty unknown.');
    if(Number.isFinite(plan.sample_error))line(result,'p','Per-sample error bound · ±'+plan.sample_error+' '+unit);
    if(plan.basis)line(result,'p',plan.basis);
  }
  line(result,'h2','Room timing at export');
  const criteria=document.createElement('a');
  criteria.href='../'+timing.protocol+'.json';
  criteria.textContent='Acceptance criteria · '+timing.protocol;
  result.append(criteria);
  if(Array.isArray(timing.board_checks) && timing.board_checks.length){
    line(result,'h3','Stationary camera fit checks');
    for(const check of timing.board_checks){
      if(!Array.isArray(check?.frames) || check.frames.length!==2 || !check.frames.every(Number.isInteger) ||
         typeof check.passed!=='boolean' || !Number.isInteger(check.corners) || !Number.isInteger(check.reconstructed))continue;
      const residual=Number.isFinite(check.rms_px)?check.rms_px.toFixed(2)+' px RMS':'no reconstructed corners';
      const edge=Number.isFinite(check.mean_edge_error_mm)?check.mean_edge_error_mm.toFixed(2)+' mm mean edge error':'no reconstructed edges';
      line(result,'p','Camera 1 frame '+check.frames[0]+' and camera 2 frame '+check.frames[1]+
        ' · '+(check.passed?'passed':'failed')+' · '+check.reconstructed+'/'+check.corners+' corners · '+residual+' · '+edge+'.');
    }
  }
  if(Array.isArray(timing.manual_wrists) && timing.manual_wrists.length){
    line(result,'h3','Reviewer wrist measurements');
    for(const wrist of timing.manual_wrists){
      if(!['right','left'].includes(wrist?.side) || !Array.isArray(wrist.frames) || wrist.frames.length!==2 ||
         !wrist.frames.every(Number.isInteger) || !Number.isFinite(wrist.depth_cm))continue;
      const floor=wrist.floor;
      const reference=Array.isArray(floor?.frames) && floor.frames.length===2 && floor.frames.every(Number.isInteger) &&
        Number.isFinite(floor.signed_height_cm) && timing.board_checks?.some(check=>check.passed && check.floor_reference &&
          check.frames[0]===floor.frames[0] && check.frames[1]===floor.frames[1]);
      line(result,'p','Camera frames '+wrist.frames.join(' / ')+' · '+wrist.side+' wrist · depth '+wrist.depth_cm.toFixed(1)+' cm · '+
        (reference?'signed floor height '+floor.signed_height_cm.toFixed(1)+' cm (board frames '+floor.frames.join(' / ')+').':'floor height unavailable.'));
      showWristImages(result,wrist);
      const taps=floor?.two_pixel_grid;
      if(reference && Number.isInteger(taps?.accepted) && taps.accepted>0 && taps.accepted<=81 &&
          Number.isFinite(taps.low_cm) && Number.isFinite(taps.high_cm) && taps.low_cm<=taps.high_cm){
        line(result,'p','Wrist tap sensitivity: '+taps.low_cm+' to '+taps.high_cm+' cm above the floor ('+
          taps.accepted+'/81 two-pixel grid samples reconstructed).');
      }
      if(Array.isArray(wrist.suggestions_at_tap)){
        wrist.suggestions_at_tap.forEach((aid,i)=>{
          if(typeof aid?.model==='string')line(result,'p','Camera '+(i+1)+' showed a '+aid.model+' wrist suggestion during the reviewer’s tap.');
        });
      }
      const repeat=wrist.repeat??wrist.image_repeat;
      if(!wrist.repeat && repeat?.reason==='stereo geometry check failed' &&
          Array.isArray(repeat.offsets_px) && repeat.offsets_px.length===2 && repeat.offsets_px.every(Number.isFinite)){
        line(result,'p','Repeat image measurements · camera rays disagreed. Camera tap offsets '+
          repeat.offsets_px.map(x=>x.toFixed(1)+' px').join(' / ')+'.');
      }
      if(['same','second'].includes(repeat?.reviewer) && Number.isFinite(repeat.separation_cm) &&
         Array.isArray(repeat.offsets_px) && repeat.offsets_px.length===2 && repeat.offsets_px.every(Number.isFinite)){
        line(result,'p','Repeat on identical frames · '+repeat.reviewer+' reviewer · 3D separation '+repeat.separation_cm.toFixed(1)+
          ' cm · camera tap offsets '+repeat.offsets_px.map(x=>x.toFixed(1)+' px').join(' / ')+'.');
      }
      if(Array.isArray(repeat?.model_comparisons) && repeat.model_comparisons.length===2){
        const views=repeat.model_comparisons.map((m,i)=>'camera '+(i+1)+' '+
          (m && Number.isFinite(m.offset_px) && m.offset_px>=0?m.offset_px.toFixed(1)+' px':'unavailable'));
        line(result,'p','Model-to-repeat wrist distance on the frozen images: '+views.join(', ')+'.');
      }
      if(reference && Number.isFinite(repeat?.signed_height_cm))line(result,'p','Repeat floor height '+repeat.signed_height_cm.toFixed(1)+' cm.');
      const corrections=Array.isArray(wrist.identity_corrections)?wrist.identity_corrections.filter(c=>
        c?.association==='different dancers' && typeof c.earlier_measurement_id==='string' &&
        Array.isArray(c.earlier_frames) && c.earlier_frames.length===2 && c.earlier_frames.every(Number.isInteger)):[];
      for(const c of corrections){
        line(result,'p','Reviewer corrected the identity between frames '+c.earlier_frames.join(' / ')+' and '+
          wrist.frames.join(' / ')+'. Different dancers. The comparison was withdrawn.');
        if(Array.isArray(c.superseded_answers) && c.superseded_answers.length){
          const history=document.createElement('details');
          line(history,'summary','Inspect superseded answers');
          for(const turn of c.superseded_answers){
            if(typeof turn?.question==='string' && typeof turn.answer==='string')line(history,'p',turn.question+' — '+turn.answer);
          }
          result.append(history);
        }
      }
      if(Array.isArray(wrist.retry_checks))for(const check of wrist.retry_checks){
        const earlier=timing.manual_wrists.find(row=>row?.requested_change?.id && row.requested_change.id===check?.goal_id);
        if(!earlier || !Array.isArray(earlier.frames) || !['lower','higher'].includes(earlier.requested_change.direction))continue;
        if(corrections.some(c=>c.earlier_measurement_id===check.earlier_measurement_id))continue;
        const range=check.reviewed_range_cm;
        if(Array.isArray(range) && range.length===2 && range.every(Number.isFinite)){
          const target=earlier.requested_change;
          line(result,'p','Frames '+earlier.frames.join(' / ')+' to '+wrist.frames.join(' / ')+': requested at least '+
            target.minimum_cm+' cm '+target.direction+'. Original and repeat readings gave '+range.join(' to ')+
            ' cm toward the target.'+(check.repeat_crosses_target?' The readings span the target; outcome uncertain.':''));
        }
      }
      const goal=wrist.requested_change;
      if(reference && ['higher','lower'].includes(goal?.direction) && Number.isFinite(goal.minimum_cm) && goal.minimum_cm>0){
        line(result,'p','Requested from frames '+wrist.frames.join(' / ')+': '+goal.direction+' by at least '+goal.minimum_cm+' cm on the retry.');
      }
    }
  }
  if(timing.export_scope)line(result,'p',timing.export_scope);
  timing.observations.forEach((rows,i)=>{
    if(!rows.length)return;
    if(['left','right'].includes(timing.rehearsal_wrist) && rows.some(r=>Object.hasOwn(r,'wrist_measurable'))){
      const analyzed=rows.filter(r=>typeof r.wrist_measurable==='boolean');
      line(result,'p','Camera '+(i+1)+' · '+timing.rehearsal_wrist+' wrist measurable in '+
        analyzed.filter(r=>r.wrist_measurable).length+' of '+analyzed.length+' analyzed snapshots.');
    }
    line(result,'p','Camera '+(i+1)+' · '+rows.length+' retained snapshots · frames '+rows[0].frame+'–'+rows.at(-1).frame+'.');
  });
  showPairedWristCoverage(result,timing);
  const cameras=timing.camera_summary;
  const verified=new Set();
  if(!Array.isArray(cameras) || !cameras.some(Boolean)){
    line(result,'p','Camera freshness could not be scored from this export.');
  } else {
    cameras.forEach((summary,i)=>{
      if(!summary)return;
      const {server_sequence_through:incoming,timed_estimates:timed,within_1500_ms:fresh}=summary;
      if(![incoming,timed,fresh].every(Number.isInteger) || incoming<=0 || fresh<0 || fresh>timed || timed>incoming){
        line(result,'p','Camera '+(i+1)+' · incomplete freshness counts.');
        return;
      }
      const rows=timing.observations[i];
      const expected=Array.isArray(rows)?cameraFreshness(rows,incoming):null;
      if(!expected || rows.some((r,j)=>!Number.isInteger(r.frame) || r.frame<1 || r.frame>incoming ||
          (j>0 && rows[j-1].frame>=r.frame)) ||
          (timing.incoming_at_export && timing.incoming_at_export[i]!==incoming) ||
          expected.frames_retrieved!==summary.frames_retrieved ||
          expected.timed_estimates!==timed || expected.within_1500_ms!==fresh){
        line(result,'p','Camera '+(i+1)+' · freshness counts disagree with the retained observations. Freshness is unverified.');
        return;
      }
      if(expected.passed_at_export)verified.add(i);
      const verdict=timed<30?'Insufficient timed observations':fresh/incoming>=0.95?'Freshness target met':'Freshness target missed';
      line(result,'p','Camera '+(i+1)+' · '+fresh+' of '+incoming+' incoming frames available within 1.5 s including clock uncertainty. '+
        timed+' frames had timing measurements. '+verdict+'.');
    });
  }
  const planned=timing.planned_camera_count;
  if(planned===1 || planned===2){
    const passed=Array.from({length:planned},(_,i)=>verified.has(i)).filter(Boolean).length;
    line(result,'p','Planned camera freshness target met by '+passed+' of '+planned+(planned===1?' camera.':' cameras.'));
  }
  showCameraCoverage(result,timing);
  const questions=timing.phrase_questions;
  const onTime=q=>q.status==='answered' && Number.isFinite(q.laptop_question_to_reply_ms) &&
    q.laptop_question_to_reply_ms>=0 && q.laptop_question_to_reply_ms<=8000;
  const count=questions.filter(onTime).length;
  line(result,'p',count+' of '+questions.length+' marked-phrase questions received a reply within 8 s across all cameras.');
  questions.forEach((q,i)=>{
    const duration=q.laptop_question_to_reply_ms;
    let reason=q.status;
    if(q.status==='answered'){
      reason=Number.isFinite(duration) && duration>=0 ? 'reply took '+(duration/1000).toFixed(3)+' s' : 'reply duration unavailable';
    }
    if(q.status==='cancelled'){
      if(q.cancel_reason==='original_note_review')reason+=' after review of the original phrase note';
      if(q.cancel_reason==='original_wrist_review')reason+=' after review of the original wrist identification';
    }
    const elapsed=q.status==='cancelled'?q.elapsed_to_cancel_ms:q.status==='failed'?q.elapsed_to_failure_ms:null;
    if(Number.isFinite(elapsed) && elapsed>=0)reason+=' ('+(elapsed/1000).toFixed(3)+' s after submission)';
    line(result,'p','Question '+(i+1)+' · camera '+q.camera+' · '+reason);
    for(const e of q.evidence??[]){
      const seconds=ms=>Number.isFinite(ms)?(ms/1000).toFixed(3)+' s':'unavailable';
      const bound=Number.isFinite(e.clock_error_ms) && e.clock_error_ms>=0?'±'+e.clock_error_ms+' ms':'unknown';
      line(result,'p',e.interval+' · last cited frame '+e.last_frame+' · age at server question '+
        seconds(e.age_at_server_question_ms)+' · age at server answer '+seconds(e.age_at_server_answer_ms)+
        ' · sampling clock uncertainty '+bound+'.');
      const peak=e.sampled_peak;
      if(Number.isInteger(peak?.frame)){
        const error=Number.isFinite(peak.clock_error_ms)?'±'+peak.clock_error_ms+' ms':'unknown';
        line(result,'p',e.interval+' · sampled peak frame '+peak.frame+' · age at server question '+
          seconds(peak.age_at_server_question_ms)+' · age at server answer '+seconds(peak.age_at_server_answer_ms)+
          ' · sampling clock uncertainty '+error+'.');
      }
    }
  });
}
function showPeakTiming(result, review, reference, q, rows, overlaps, dancerConflict, visual=null) {
  const units=review.criterion?.unit==='arm_lengths'?'projected arm lengths':'% of image height';
  const key=review.criterion?.unit==='arm_lengths'?'projected_arm_lengths_at_peak':'peak_percent_image_height';
  const peaks=[];
  for(const [i,name] of ['original','retry'].entries()){
    const events=(review.intervals??[]).filter(e=>e.id===name && e.camera===reference.camera);
    const cited=q.evidence?.filter(e=>e.interval===name);
    if(events.length!==1 || cited?.length!==1)continue;
    const e=events[0], citation=cited[0], phrase=reference.phrases?.[name];
    if(e.first_frame!==citation.first_frame || e.last_frame!==citation.last_frame ||
       !Number.isInteger(e.peak_frame) || e.peak_frame<e.first_frame || e.peak_frame>e.last_frame ||
       !Number.isFinite(e[key]))continue;
    const samples=rows.filter(row=>row.frame===e.peak_frame);
    const cue=visual?{room_ms:visual[name].visible_ms,clock_error_ms:0}:phrase?.cue_mark;
    if(samples.length!==1 || !Number.isFinite(samples[0].draw_ms) || !Number.isFinite(cue?.room_ms))continue;
    const sample=samples[0];
    const offset=sample.draw_ms-cue.room_ms;
    if(!visual)line(result,'p',(i?'Retry':'Original')+' sampled wrist peak · frame '+e.peak_frame+' · '+e[key]+' '+units+
      ' · '+(offset/1000).toFixed(3)+' s relative to the reviewer’s cue.');
    const intervalRows=rows.filter(row=>row.frame>=e.first_frame && row.frame<=e.last_frame);
    const timedContinuously=intervalRows.length===e.sequence_count && intervalRows.every((row,j)=>
      Number.isFinite(row.draw_ms) && (!j || (row.frame===intervalRows[j-1].frame+1 &&
      row.draw_ms>=intervalRows[j-1].draw_ms && row.draw_ms-intervalRows[j-1].draw_ms<=1500)));
    const [start,end]=reference.marks.slice(2*i,2*i+2).map(m=>m.room_ms);
    const inside=intervalRows.filter(row=>row.draw_ms>=start && row.draw_ms<=end);
    if(timedContinuously && inside.length){
      const leading=inside[0].draw_ms-start, trailing=end-inside.at(-1).draw_ms;
      if(Math.max(leading,trailing)>1500){
        line(result,'p','The '+name+' samples leave '+(leading/1000).toFixed(2)+' s at the start and '+
          (trailing/1000).toFixed(2)+' s at the end of the phone reviewer’s phrase uncovered. Cue-relative peak comparison is uncertain.');
        continue;
      }
    }
    if(e.start_gap_s>1.5 || e.end_gap_s>1.5){
      line(result,'p','The '+name+' recording has a gap at a marked interval boundary. Cue-relative peak comparison is uncertain.');
      continue;
    }
    if(visual && Number.isInteger(e.sequence_count) && e.measurable!==e.sequence_count){
      line(result,'p',name+' wrist height was measurable in '+e.measurable+' of '+e.sequence_count+' expected samples.');
    }
    if(!timedContinuously || !overlaps[i] || sample.draw_ms<reference.marks[2*i].room_ms || sample.draw_ms>reference.marks[2*i+1].room_ms ||
       !Number.isInteger(e.sequence_count) || e.sequence_count<=0 || e.measurable!==e.sequence_count || e.max_sample_gap_s>1.5 || ![sample.clock_error_ms,cue.clock_error_ms].every(v=>Number.isFinite(v) && v>=0))continue;
    const peaksForEvent=savedPeakFrames(e,review.criterion);
    if(!peaksForEvent)continue;
    const {legacy,frames,bounded,candidates}=peaksForEvent;
    const maxima=candidates.map(n=>intervalRows.find(row=>row.frame===n));
    if(maxima.some(row=>!row || !Number.isFinite(row.clock_error_ms) || row.clock_error_ms<0 ||
       row.draw_ms<reference.marks[2*i].room_ms || row.draw_ms>reference.marks[2*i+1].room_ms))continue;
    if(frames.length>1)line(result,'p',frames.length+' samples share this maximum. First at frame '+
      frames[0]+', last at frame '+frames.at(-1)+'.');
    if(bounded)line(result,'p',candidates.length+' possible peak sample(s) with the stated height error of ±'+
      review.criterion.sample_error+' '+units+'.');
    peaks.push({bounded,offset,error:sample.clock_error_ms+cue.clock_error_ms,legacy,tied:frames.length>1,
      earliest:Math.min(...maxima.map(r=>r.draw_ms-r.clock_error_ms))-cue.room_ms-cue.clock_error_ms,
      latest:Math.max(...maxima.map(r=>r.draw_ms+r.clock_error_ms))-cue.room_ms+cue.clock_error_ms});
  }
  if(dancerConflict){
    line(result,'p','Cue-relative peak comparison withheld because the dancer identifiers disagree.');
    return;
  }
  const orientations=new Set((review.intervals??[]).flatMap(e=>e.image_orientations??[]));
  if(orientations.size>1){
    line(result,'p','The primary image orientation changed in the recorded samples. Cue-relative peak comparison requires a comparable view.');
    return;
  }
  const capturedSources=new Set((review.intervals??[]).flatMap(e=>e.camera_sources??[]));
  if(capturedSources.size>1){
    line(result,'p','The primary camera source changed in the recorded samples. Cue-relative peak comparison requires a comparable view.');
    return;
  }
  const sources=reference.marks.map(mark=>mark.camera_source).filter(Number.isInteger);
  if(new Set(sources).size>1){
    line(result,'p','Different device cameras supplied the phone reference marks. The cue-relative peak comparison requires a comparable view.');
    return;
  }
  const a=reference.phrases?.original,b=reference.phrases?.retry;
  const referenceViews=new Set(reference.marks.map(mark=>mark.camera_view).filter(Boolean));
  if(!visual){
    for(const phrase of [a,b]){
      if(phrase?.cue_mark?.camera_view)referenceViews.add(phrase.cue_mark.camera_view);
    }
  }
  const intervalViews=(review.intervals??[]).filter(e=>e.camera===reference.camera)
    .flatMap(e=>e.camera_sources??[]);
  if(referenceViews.size && new Set([...referenceViews,...intervalViews]).size>1){
    line(result,'p','The phone reference and recorded intervals span different camera views. Cue-relative peak comparison requires a comparable view.');
    return;
  }
  const cueLabel=s=>(s??'').trim().toLowerCase().replace(/\s+/g,' ');
  const teacherCue=cueLabel(review.criterion?.timing_cue);
  if(teacherCue && [a,b].some(phrase=>cueLabel(phrase?.cue)!==teacherCue)){
    line(result,'p','Cue-relative peak comparison unavailable. The teacher specified “'+review.criterion.timing_cue+
      '”. Both independent cue labels must match it.');
    return;
  }
  if(['different','uncertain'].includes(q.performer_status??review.performer_reviews?.at(-1))){
    line(result,'p','Cue-relative timing across repetitions is unavailable given the reviewer’s dancer identification.');
    return;
  }
  if(peaks.length!==2 || !a?.dancer?.trim() || a.dancer.trim()!==b?.dancer?.trim() ||
     !cueLabel(a.cue) || cueLabel(a.cue)!==cueLabel(b?.cue) || review.view_status!=='setup'){
    line(result,'p','Cue-relative peak comparison unavailable. It requires matching dancer and cue labels, a comparable view, complete measurements with no sampling gap over 1.5 s in both matched intervals, and clock bounds.');
    return;
  }
  if(visual){
    if(peaks.some(p=>p.legacy)){
      line(result,'p','The saved record identifies only the first maximum. Timing across all candidate peaks is unavailable.');
      return;
    }
    const low=visual.retry.low-visual.original.high, high=visual.retry.high-visual.original.low;
    const order=low>0?'The retry peaked later.':high<0?'The retry peaked earlier.':'The order is unresolved.';
    line(result,'p','Retry minus original, relative to the marked visible cues: '+(low/1000).toFixed(3)+' to '+
      (high/1000).toFixed(3)+' s. '+order+' This compares saved wrist samples.');
    const differences=mergeTimeRanges(visual.retry.ranges.flatMap(([a,b])=>
      visual.original.ranges.map(([c,d])=>[a-d,b-c])));
    if(differences.length>1){
      line(result,'p','Separate windows for the retry timing difference: '+formatTimeRanges(differences)+'.');
    }
    return;
  }
  const cueMarks=[a.cue_mark,b.cue_mark];
  const hasTapBounds=cueMarks.every(c=>Number.isFinite(c.tap_error_ms) && c.tap_error_ms>=0 &&
    typeof c.tap_error_basis==='string' && c.tap_error_basis.trim());
  if(hasTapBounds && peaks.every(p=>!p.legacy)){
    const tapError=cueMarks[0].tap_error_ms+cueMarks[1].tap_error_ms;
    const low=peaks[1].earliest-peaks[0].latest-tapError;
    const high=peaks[1].latest-peaks[0].earliest+tapError;
    const direction=low>0?'The retry peaked later.':high<0?'The retry peaked earlier.':'The order is unresolved.';
    line(result,'p','Retry minus original sampled peak time relative to cue ranges from '+(low/1000).toFixed(3)+
      ' to '+(high/1000).toFixed(3)+' s including clock and reviewer tap bounds. '+direction+
      (peaks.every(p=>p.bounded)?' The range includes the stated height error.':' This compares measured maxima.')+
      ' Motion between samples is unknown.');
    return;
  }
  const change=peaks[1].offset-peaks[0].offset, error=peaks[1].error+peaks[0].error;
  if(!peaks.some(p=>p.bounded))line(result,'p','No per-sample height error bound was supplied. Timing below describes the measured maxima.');
  if(peaks.some(p=>p.tied || p.bounded)){
    if(peaks.some(p=>p.legacy)){
      line(result,'p','The older interval record lacks the last maximum needed to compare tied peaks.');
      return;
    }
    const [original,retry]=peaks;
    const low=retry.earliest-original.latest;
    const high=retry.latest-original.earliest;
    if(original.bounded && retry.bounded){
      const order=low>0?'All candidate retry peaks were later.':high<0?'All candidate retry peaks were earlier.':
        'The stated height and clock errors leave the order unresolved.';
      line(result,'p','Retry minus original possible peak time relative to cue ranges from '+(low/1000).toFixed(3)+
        ' to '+(high/1000).toFixed(3)+' s. '+order+' Reviewer tap delay and motion between samples are unknown.');
      return;
    }
    const direction=low>0?'Every sampled retry maximum was later.':high<0?'Every sampled retry maximum was earlier.':
      'The order depends on the sampled maximum or clock uncertainty.';
    line(result,'p','Retry minus original sampled peak time relative to cue ranges from '+(low/1000).toFixed(3)+
      ' to '+(high/1000).toFixed(3)+' s including clock bounds. '+direction+' Reviewer tap delay is unknown.');
    return;
  }
  if(peaks.some(p=>p.legacy))line(result,'p','This export identifies the first sampled maximum. Later equal maxima were not recorded.');
  const ordering=Math.abs(change)<=error?'Clock uncertainty leaves the order unresolved.':
    'The retry’s first sampled peak was '+(change>0?'later':'earlier')+' relative to the reviewer’s tap.';
  line(result,'p','Retry minus original peak time relative to cue · '+(change/1000).toFixed(3)+
    ' s (clock bound ±'+(error/1000).toFixed(3)+' s). '+ordering+
    ' Reviewer tap delay and motion between samples are unknown.');
}
function showPhoneSampleAges(result,reference){
  const details=document.createElement('details');
  line(details,'summary','Phone preview age at reviewer taps');
  line(details,'p','Elapsed time since the phone browser sampled the preview. Camera exposure delay and reviewer reaction time are separate.');
  for(const [index,name] of ['original','retry'].entries()){
    const [start,end]=reference.marks.slice(index*2,index*2+2);
    const cue=reference.phrases?.[name]?.cue_mark;
    const age=mark=>{
      if(!mark)return 'unmarked';
      const ms=mark.sample_age_at_tap_ms;
      return Number.isFinite(ms) && ms>=0 ? ms+' ms' : 'unavailable';
    };
    line(details,'p',(index?'Retry':'Original')+' · cue '+age(cue)+' · start '+age(start)+' · end '+age(end));
  }
  for(const revision of reference.boundary_revisions??[]){
    const {previous,replacement}=revision;
    if(previous?.boundary===replacement?.boundary && Number.isFinite(previous?.room_ms) && Number.isFinite(replacement?.room_ms)){
      line(details,'p','Reviewer replaced '+previous.boundary+' at '+(previous.room_ms/1000).toFixed(3)+' s with '+(replacement.room_ms/1000).toFixed(3)+' s on the room clock.');
    }
  }
  result.append(details);
}
function intervalOverlap(a,b,c,d){
  return Math.max(0,Math.min(b,d)-Math.max(a,c))/(Math.max(b,d)-Math.min(a,c));
}
function showOriginalTapScore(result,revisions,name,bounds,c,d,current){
  const boundaries=[name+' start',name+' end'];
  const edits=revisions.filter(r=>boundaries.includes(r.previous?.boundary));
  if(!edits.length)return;
  const original=[...bounds];
  for(const edit of edits.reverse()){
    const index=boundaries.indexOf(edit.previous.boundary);
    if(edit.replacement?.boundary!==boundaries[index] || edit.replacement.room_ms!==original[index] ||
       !Number.isFinite(edit.previous.room_ms) || edit.previous.room_ms>=original[index]){
      line(result,'p','The recorded corrections do not establish the first tap times.');
      return;
    }
    original[index]=edit.previous.room_ms;
  }
  if(original[1]<=original[0]){
    line(result,'p','The first tap times do not establish an ordered interval.');
    return;
  }
  const previous=intervalOverlap(...original,c,d);
  const label=score=>(100*score).toFixed(2)+'% ('+(score>=.70?'met':'below')+' the 70% criterion)';
  line(result,'p','Same cited frames scored against first taps · '+label(previous)+
    '. Against corrected taps · '+label(current)+'.');
}
function showIdentityHistory(result,q){
  if(q.later_original_wrist_reviews?.length)line(result,'p','Historical answer · later original wrist reviews in order · '+
    q.later_original_wrist_reviews.map(change=>change.current?'wrong wrist':'objection withdrawn').join(' → ')+'.');
  if(q.later_wrist_reviews?.length)line(result,'p','Historical answer · later retry wrist reviews in order · '+
    q.later_wrist_reviews.map(change=>change.current?'wrong wrist':'objection withdrawn').join(' → ')+'.');
  const later=Array.isArray(q.later_identity_reviews)?q.later_identity_reviews:[];
  const revised=later.length>0;
  if(revised)line(result,'p','Historical answer · dancer identification was revised after this question: '+
    [q.performer_status,...later.map(change=>change.current)].join(' → ')+'.');
  return revised;
}
function showReviewedAnswer(result,t){
    line(result,'h2','Teacher’s answer review · '+reviewOutcome(t));
    if(t.sampled_threshold_assessment && t.review_kind!=='unsupported_measurement')
      line(result,'p','Sampled wrist comparison at review · '+t.sampled_threshold_assessment);
    if(t.view_review_frames){
      const f=t.view_review_frames;
      line(result,'p','Camera framing judgment · '+t.view_status+' · camera '+f.camera+', original frame '+f.original+', retry frame '+f.retry+'.');
    }
    line(result,'p','Question · '+t.question);
    line(result,'p','Coach’s answer · '+t.answer);
}
function hasDialogue(turn){
  return turn.status==='answered' && typeof turn.dialogue?.question==='string' && typeof turn.dialogue.answer==='string';
}
function showSavedDialogue(result,q){
  if(!hasDialogue(q))return;
  line(result,'h2','Saved conversation');
  line(result,'p','Question · '+q.dialogue.question);
  line(result,'p','Coach’s answer · '+q.dialogue.answer);
  if(q.original_wrist_disputed)line(result,'p','The reviewer disputed the original wrist overlay at this question.');
  if(q.retry_wrist_disputed)line(result,'p','The reviewer disputed the retry wrist overlay at this question.');
  if(q.performer_status)line(result,'p','Dancer identification at this question · '+q.performer_status);
}
function showFollowupSource(result,questions,index){
  const question=questions[index];
  if(!question.followup_to_turn_id)return;
  const matches=questions.flatMap((q,i)=>q.turn_id===question.followup_to_turn_id?[i]:[]);
  const source=questions[matches[0]];
  const sameBounds=(a,b)=>Array.isArray(a) && Array.isArray(b) && a.length===b.length && a.every((v,i)=>v===b[i]);
  if(matches.length!==1 || matches[0]>=index || source.camera!==question.camera || source.status!=='answered' ||
     !sameBounds(source.original_bounds,question.original_bounds) ||
     (source.phrase_bounds && !sameBounds(source.phrase_bounds,question.phrase_bounds))){
    line(result,'p','The selected earlier answer could not be matched to this rehearsal comparison.');
    return;
  }
  const button=document.createElement('button');
  button.textContent='Inspect earlier question '+(matches[0]+1)+' · camera '+source.camera;
  button.onclick=()=>{el('turn').value=String(matches[0]);display();el('turn').focus();};
  result.append(button);
}
function display() {
  const {timing, reference, marks} = loaded;
  const q = timing.phrase_questions[Number(el('turn').value)];
  if(!reference){
    const result=el('results'),review=loaded.reviews.get(Number(el('turn').value));
    result.replaceChildren();
    showFollowupSource(result,timing.phrase_questions,Number(el('turn').value));
    showIdentityHistory(result,q);
    if(review)showReviewedAnswer(result,review);else showSavedDialogue(result,q);
    for(const e of q.evidence??[]){
      line(result,'p',e.interval+' · camera '+q.camera+' · frames '+e.first_frame+'–'+e.last_frame);
    }
    if(review)showSavedReplay(result,review,q,timing.observations[q.camera-1],timing.observations[2-q.camera]);
    else for(const e of q.evidence??[]){
      const match=[...loaded.reviews].find(([,r])=>r.timing.camera===q.camera &&
        r.replay_media?.intervals?.[e.interval] && r.intervals?.some(v=>v.id===e.interval &&
        v.first_frame===e.first_frame && v.last_frame===e.last_frame));
      if(!match){
        const marked=timing.marked_repetitions?.intervals.find(v=>v.id===e.interval && v.camera===q.camera &&
          v.first_frame===e.first_frame && v.last_frame===e.last_frame);
        const panel=marked && Array.from(el('marked-replay').querySelectorAll('.saved-phrase')).find(p=>p.dataset.interval===marked.id);
        if(panel){
          const play=document.createElement('button');
          play.textContent='Replay marked '+marked.id+' · frames '+e.first_frame+'–'+e.last_frame;
          play.onclick=()=>panel.dispatchEvent(new Event('replay-interval'));
          result.append(play);
        }
        continue;
      }
      const button=document.createElement('button');
      button.textContent='Open saved '+e.interval+' images · frames '+e.first_frame+'–'+e.last_frame;
      button.onclick=()=>{
        el('turn').value=String(match[0]);display();
        const panel=Array.from(result.querySelectorAll('.saved-phrase')).find(p=>p.dataset.interval===e.interval);
        if(panel){panel.tabIndex=-1;panel.focus();panel.scrollIntoView({block:'center'});}
      };
      result.append(button);
    }
    showRoomTiming(result,timing);
    el('status').textContent=(review || hasDialogue(q)?'Saved answer and citations loaded. ':'Timing and citations loaded without dialogue. ')+'Add the phone reference to score interval overlap.';
    return;
  }
  const rows = timing.observations[reference.camera-1];
  const draw = new Map(rows.map(row => [row.frame,row.draw_ms]));
  const result = el('results');
  result.replaceChildren();
  showFollowupSource(result,timing.phrase_questions,Number(el('turn').value));
  showTeacherCoverage(result,timing,reference.camera,loaded.reviews);
  showPhoneSampleAges(result,reference);
  const passes = [];
  for (const [i,name] of ['original','retry'].entries()) {
    const [a,b] = marks.slice(2*i,2*i+2);
    const e = (q.evidence || []).filter(event => event.interval === name);
    const c = e.length === 1 ? draw.get(e[0].first_frame) : null;
    const d = e.length === 1 ? draw.get(e[0].last_frame) : null;
    const valid = q.status==='answered' && Number.isFinite(c) && Number.isFinite(d) && d>c;
    const overlap = valid ? intervalOverlap(a,b,c,d) : null;
    passes.push(valid && overlap >= .70);
    line(result,'h2',name==='original'?'Original':'Retry');
    line(result,'p',valid ? 'Interval overlap '+(100*overlap).toFixed(2)+'% · frames '+e[0].first_frame+'–'+e[0].last_frame : 'A timed citation for this interval is unavailable.');
    if(valid && reference.boundary_revisions?.length)showOriginalTapScore(result,reference.boundary_revisions,name,[a,b],c,d,overlap);
    if(valid && Number.isFinite(e[0].age_at_server_question_ms) && Number.isFinite(e[0].age_at_server_answer_ms)){
      const seconds = ms => (ms/1000).toFixed(2)+' s';
      line(result,'p','Age of last cited sample at question · '+seconds(e[0].age_at_server_question_ms)+
        ' · at answer · '+seconds(e[0].age_at_server_answer_ms));
    }
    const phrase = reference.phrases?.[name];
    if(phrase?.dancer)line(result,'p','Reviewer’s dancer identifier · '+phrase.dancer);
    if(phrase?.cue)line(result,'p','Reviewer’s cue · '+phrase.cue);
    const cue = phrase?.cue_mark?.room_ms;
    if(cue!=null) {
      const tap=phrase.cue_mark;
      if(Number.isFinite(tap.tap_error_ms) && tap.tap_error_ms>=0 && typeof tap.tap_error_basis==='string' && tap.tap_error_basis.trim()){
        line(result,'p','Reviewer’s cue tap bound ±'+tap.tap_error_ms+' ms · '+tap.tap_error_basis);
      }
      const offset = t => ((t-cue)/1000).toFixed(3)+' s';
      line(result,'p','Reviewer-marked start relative to cue · '+offset(a));
      if(valid)line(result,'p','First cited sample relative to cue · '+offset(c));
    } else line(result,'p','Cue time unknown.');
  }
  const originalDancer=reference.phrases?.original?.dancer?.trim();
  const retryDancer=reference.phrases?.retry?.dancer?.trim();
  if(originalDancer && retryDancer && originalDancer!==retryDancer){
    line(result,'p','The independent reviewer used different dancer identifiers. Resolve who performed each repetition before judging a change for one dancer.');
  }
  const t=loaded.reviews.get(Number(el('turn').value));
  const citedPhrases=['original','retry'].filter(id=>q.evidence?.some(e=>e.interval===id));
  const labels=[originalDancer,retryDancer,t?.teacher_cited_dancers?.original?.trim(),t?.teacher_cited_dancers?.retry?.trim()];
  const dancerConflict=citedPhrases.length===2 && new Set(labels.filter(Boolean)).size>1;
  for(const id of citedPhrases){
    const revision=q.later_note_revisions?.[id];
    if(Number.isInteger(revision) && revision>1)line(result,'p','Historical phrase description · the reviewer later revised the '+
      id+' description (revision '+revision+'). The saved answer reflects the earlier note.');
  }
  const revised=showIdentityHistory(result,q);
  if(!t)showSavedDialogue(result,q);
  if(t){
    showReviewedAnswer(result,t);
    for(const id of ['original','retry']){
      if(!q.evidence?.some(e=>e.interval===id))continue;
      const seen=t.teacher_cited_dancers?.[id]?.trim(), expected=reference.phrases?.[id]?.dancer?.trim();
      const match=seen && expected ? (seen===expected?'Identifiers match.':'Identifiers differ. Inspect the citation before attributing this movement.') :
        'Identifier comparison unavailable.';
      line(result,'p',id+' dancer · teacher identified '+(seen||'unknown')+' in the citation · phone reviewer marked '+
        (expected||'unknown')+'. '+match);
    }
    const visibleCues={},visibleComparison=document.createElement('section');
    showSavedReplay(result,t,q,rows,timing.observations[2-reference.camera],(id,bounds)=>{
      visibleCues[id]=bounds;
      visibleComparison.replaceChildren();
      if(revised || t.review_kind==='unsupported_measurement' || !visibleCues.original || !visibleCues.retry)return;
      line(visibleComparison,'h3','Timing from the two visible cues');
      showPeakTiming(visibleComparison,t,reference,q,rows,passes,dancerConflict,visibleCues);
    },reference);
    result.append(visibleComparison);
    if(!revised && t.review_kind!=='unsupported_measurement')showPeakTiming(result,t,reference,q,rows,passes,dancerConflict);
    for(const [interval,label] of [['original','Original'],['retry','Retry']]){
      const notes=t.interpretations?.[interval];
      if(!Array.isArray(notes) || !notes.length)continue;
      line(result,'h3',label+' interpretation when this answer was given');
      notes.forEach((note,i)=>line(result,'p',(i===notes.length-1?'Current':'Superseded')+' · '+note));
    }
    if(t.track_origin)line(result,'p','Reviewer selected pose '+t.track_origin.pose+' in camera '+t.timing.camera+
      ', frame '+t.track_origin.frame+'. The laptop followed the shoulders across consecutive frames.');
    for(const r of t.track_origin?.resumptions??[]){
      line(result,'p','Last matched frame '+r.last_matched+' · track lost at '+r.loss_frame+
        ' · reviewer confirmed pose '+r.confirmed_pose+' at frame '+r.confirmed_frame+'.');
    }
    if(t.performer_reviews?.length)line(result,'p','Dancer identification across phrases, in review order · '+t.performer_reviews.join(' → '));
    const viewLabel={setup:'Stationary as set up',changed:'Reviewer reported a changed view',uncertain:'Reviewer could not confirm a comparable view'};
    if(viewLabel[t.view_status])line(result,'p','Camera view across repetitions · '+viewLabel[t.view_status]);
    if(t.criterion?.timing_cue)line(result,'p','Teacher’s timing cue · '+t.criterion.timing_cue);
    if(t.criterion?.phrase)line(result,'p','Requested phrase and cue · '+t.criterion.phrase);
    if(t.criterion?.side && Number.isFinite(t.criterion.minimum))
      line(result,'p','Requested change · raise the '+t.criterion.side+' wrist by at least '+t.criterion.minimum+(t.criterion.unit==='arm_lengths'?' projected arm lengths.':' percentage points of image height.'));
    for(const [key,label] of [['evidence','Visible evidence supports the claim'],t.review_kind==='unsupported_measurement'?['abstention','Explains the limit and withholds an unsupported value']:['change','Addresses the requested change'],['wording','Wording suits this dancer']]){
      const rating={yes:'Yes',no:'No',uncertain:'Cannot judge'}[t.ratings[key]];
      line(result,'p',label+' · '+rating);
    }
    line(result,'p','Teacher’s reason · '+t.ratings.reason);
  }
  const provenance=document.createElement('details');
  line(provenance,'summary','Models and software for this question');
  line(provenance,'p','Language model reported by the inference server · '+(q.producer?.model??'Unknown'));
  line(provenance,'p','Answer method · '+(q.producer?.answer_method??'Unknown'));
  line(provenance,'p','Coach service SHA-256 · '+(q.producer?.reference_api_sha256??'Unknown'));
  line(provenance,'p','Room service SHA-256 · '+(q.producer?.live_room_sha256??'Unknown'));
  const cited=rows.filter(row=>(q.evidence??[]).some(e=>row.frame>=e.first_frame && row.frame<=e.last_frame));
  const versions=new Set(cited.map(row=>row.pose_producer));
  for(const index of versions){
    const p=Number.isInteger(index)?timing.pose_producers?.[index]:null;
    if(!p)continue;
    line(provenance,'p',p.model+' · MediaPipe '+p.mediapipe_version+' · weights SHA-256 '+p.model_sha256+
      ' · pose service SHA-256 '+p.code_sha256);
  }
  const known=cited.filter(row=>Number.isInteger(row.pose_producer) && timing.pose_producers?.[row.pose_producer]);
  line(provenance,'p',known.length+' of '+cited.length+' retained frames in the cited intervals identify the pose model. '+
    'Crop search was enabled on '+known.filter(r=>r.crop_search===true).length+' of those frames.');
  result.append(provenance);
  showRoomTiming(result,timing);
  const ms = q.laptop_question_to_reply_ms;
  if(Number.isFinite(ms))line(result,'p','Laptop question-to-reply time · '+(ms/1000).toFixed(2)+' s');
  el('status').textContent = t?.review_kind==='unsupported_measurement'
    ? 'Unsupported measurement question · '+reviewOutcome(t) : passes.every(Boolean)
    ? 'Both intervals meet the 70% overlap criterion.' : 'The two intervals did not both meet the 70% overlap criterion.';
  if(citedPhrases.length===1 && t?.review_kind!=='unsupported_measurement'){
    const id=citedPhrases[0],matched=passes[id==='original'?0:1];
    el('status').textContent='Only the '+id+' interval was cited. Its timing '+(matched?'meets':'does not meet')+' the 70% overlap criterion.';
    const seen=t?.teacher_cited_dancers?.[id]?.trim(), expected=reference.phrases?.[id]?.dancer?.trim();
    if(seen && expected && seen!==expected)el('status').textContent+=' Dancer attribution unresolved. The recorded identifiers differ.';
  }
  const identity=q.performer_status??t?.performer_reviews?.at(-1);
  if(citedPhrases.length===2 && ['different','uncertain'].includes(identity)){
    const reason=identity==='different'?'the reviewer identified different dancers':'the reviewer could not identify the same dancer';
    el('status').textContent+=' Same-dancer change withheld because '+reason+'.';
    line(result,'p','Dancer identification when this question was asked · '+reason+'.');
  }
  if(revised)el('status').textContent+=' This answer predates a dancer identification correction.';
  if(dancerConflict)el('status').textContent+=' Same-dancer comparison unresolved. The recorded dancer identifiers differ.';
}
function showMarkedRepetitions(timing){
  const marks=timing.marked_repetitions;
  if(!marks)return;
  const camera=marks.timing?.camera;
  const events=marks.intervals;
  if(marks.timing?.room_id!==timing.room_id || ![1,2].includes(camera) ||
     !Array.isArray(events) || ![1,2].includes(events.length) ||
     events.some((e,i)=>e?.camera!==camera || e.id!==['original','retry'][i] ||
       !Number.isInteger(e.first_frame) || !Number.isInteger(e.last_frame) || e.first_frame>e.last_frame ||
       (i && e.first_frame<=events[i-1].last_frame)))throw Error('The saved repetition marks do not match this room.');
  const observed=timing.observations.map(rows=>new Map(rows.map(row=>[row.frame,row])));
  for(const event of events){
    const frames=marks.replay_media?.intervals?.[event.id]?.frames;
    if(!Array.isArray(frames) || !frames.length || frames.length>120)
      throw Error('The marked interval has no usable camera snapshots.');
    for(const frame of frames){
      const a=observed[camera-1].get(frame.frame);
      if(!a)throw Error('A marked snapshot is missing from the room timing.');
      if(!frame.companion)continue;
      const o=frame.companion,b=observed[2-camera].get(o.frame);
      if(!b || ![a.draw_ms,b.draw_ms,a.clock_error_ms,b.clock_error_ms].every(n=>Number.isFinite(n) && n>=0) ||
         b.draw_ms-a.draw_ms!==o.gap_ms || a.clock_error_ms+b.clock_error_ms!==o.error_ms ||
         Math.abs(o.gap_ms)+o.error_ms>250)throw Error('The companion snapshot does not match the room timing.');
    }
  }
  const panel=el('marked-replay');
  line(panel,'h2','Reviewer-marked camera replays');
  showSavedReplay(panel,marks,null,timing.observations[camera-1],timing.observations[2-camera]);
}

async function load(example=false) {
  const version = ++revision;
  resetExampleChat();
  el('marked-replay').replaceChildren();
  loaded = null;
  el('results').replaceChildren();
  el('turn').replaceChildren();
  el('turn-label').hidden=true;
  el('status').textContent='';
  el('example-note').hidden=example!==true;
  el('identity-example-note').hidden=example!=='identity';
  const files = ['timing','reference'].map(id=>el(id).files[0]);
  const teacherFiles=Array.from(el('teacher').files);
  el('remove-teacher').hidden=!teacherFiles.length;
  if(!example && !files[0]){
    if(files[1] || teacherFiles.length)el('status').textContent='Open the laptop room timing file for this rehearsal.';
    return;
  }
  files.push(...teacherFiles);
  try {
    let records;
    if(example){
      el('status').textContent='Opening the simulated rehearsal…';
      const response=await fetch(example==='identity'?'simulated-identity-review.json':'simulated-raise.json');
      if(!response.ok)throw Error('Could not load the simulated rehearsal.');
      records=await response.json();
    }else records=await Promise.all(files.map(async f => f ? JSON.parse(await f.text()) : null));
    const [timing,reference,...teachers]=records;
    if(version!==revision)return;
    if(!timing?.room_id || !['rehearsal-v1','rehearsal-v2'].includes(timing.protocol) ||
       (timing.protocol==='rehearsal-v2' && timing.planned_camera_count!==2) ||
       !Array.isArray(timing.observations) || timing.observations.length!==2 ||
       !timing.observations.every(rows=>Array.isArray(rows) && rows.every(r=>Number.isInteger(r?.frame))) ||
       !Array.isArray(timing.phrase_questions))throw Error('Choose a rehearsal room timing export.');
    showMarkedRepetitions(timing);
    const reviews=new Map();
    for(const teacher of teachers){
      const turn=reviewedTurn(timing,reference,teacher);
      if(reviews.has(turn))throw Error('Select one teacher review per answer.');
      reviews.set(turn,teacher);
    }
    const hasFollowups=timing.phrase_questions.some(q=>typeof q.followup_to_turn_id==='string' && q.followup_to_turn_id.length);
    if(!reference && (reviews.size || timing.phrase_questions.some(hasDialogue) || hasFollowups)){
      timing.phrase_questions.forEach((q,i)=>{
        if(!reviews.has(i) && !hasDialogue(q) && !(hasFollowups && q.status==='answered'))return;
        const subject=q.performer_status==='same'?'same dancer confirmed':
          q.performer_status==='uncertain'?'identity uncertain':q.performer_status==='different'?'different dancers':'';
        const label='Question '+(i+1)+' · camera '+q.camera+(subject?' · '+subject:'');
        el('turn').add(new Option(label,i));
      });
      if(reviews.size)el('turn').value=String(Math.min(...reviews.keys()));
      loaded={timing,reference:null,reviews};
      el('turn-label').hidden=false;
      display();
      return;
    }
    if(!reference){
      showRoomTiming(el('results'),timing);
      el('status').textContent='Room timing loaded. Add the phone reference to review the marked intervals.';
      return;
    }
    if(reference?.room_id!==timing.room_id || timing.protocol!==reference.protocol)
      throw Error('Choose exports from the same rehearsal.');
    const camera = reference.camera;
    if(![1,2].includes(camera) || !Array.isArray(timing.observations?.[camera-1]) || !Array.isArray(timing.phrase_questions))
      throw Error('The camera or question records are missing.');
    const marks = reference.marks?.map(m=>m.room_ms);
    const names = ['original start','original end','retry start','retry end'];
    if(marks?.length!==4 || marks.some((t,i)=>!Number.isFinite(t) || (i && t<=marks[i-1]) || reference.marks[i].boundary!==names[i]))
      throw Error('Four ordered reference marks are required.');
    for(const [i,name] of ['original','retry'].entries()){
      const t=reference.phrases?.[name]?.cue_mark?.room_ms;
      if(t!=null && (!Number.isFinite(t)||t>marks[2*i+1]))throw Error('A cue time falls outside the reference record.');
    }
    const turns = el('turn');
    timing.phrase_questions.forEach((q,i)=>{
      if(q.camera===camera)turns.add(new Option('Question '+(i+1)+' · camera '+camera+' · '+q.status+(q.status==='answered'?' · '+reviewOutcome(reviews.get(i)):''),i));
    });
    if(!turns.length){
      showRoomTiming(el('results'),timing);
      showPhoneSampleAges(el('results'),reference);
      el('status').textContent='No scored questions used this camera.';
      return;
    }
    if(reviews.size)turns.value=String(Math.min(...reviews.keys()));
    loaded={timing,reference,marks,reviews};
    el('example-chat').hidden=!example;
    el('turn-label').hidden=false;
    display();
  }catch(error){
    if(version!==revision)return;
    el('marked-replay').replaceChildren();
    loaded=null;el('turn-label').hidden=true;el('results').replaceChildren();
    el('status').textContent=error instanceof SyntaxError?'Choose valid JSON exports.':error.message;
  }
}
el('example').onclick=()=>{
  for(const id of ['timing','reference','teacher'])el(id).value='';
  load(true);
};
el('identity-example').onclick=()=>{
  for(const id of ['timing','reference','teacher'])el(id).value='';
  load('identity');
};
el('remove-teacher').onclick=()=>{el('teacher').value='';load();};
for(const id of ['timing','reference','teacher'])el(id).onchange=()=>load();
el('turn').onchange=()=>{if(loaded)display();};

let chatRequest;
const chatHistory=[];
const chat=el('example-chat'), chatForm=chat.querySelector('form');
function resetExampleChat(){
  chatRequest?.abort();
  chat.hidden=true;
  chatHistory.length=0;
  chatForm.reset();
  chatForm.querySelector('button').disabled=false;
  chat.querySelector('[role=status]').textContent='';
  el('example-answers').replaceChildren();
}
chatForm.onsubmit=async event=>{
  event.preventDefault();
  const question=chatForm.querySelector('textarea').value.trim();
  if(!question || chat.hidden)return;
  const request=new AbortController();
  chatRequest=request;
  const submit=chatForm.querySelector('button'), status=chat.querySelector('[role=status]');
  submit.disabled=true;
  status.textContent='Reading the saved rehearsal…';
  try{
    const response=await fetch('../../rehearsal-example-chat',{method:'POST',signal:request.signal,
      headers:{'Content-Type':'application/json'},body:JSON.stringify({question,history:chatHistory.slice(-4)})});
    if(!response.ok)throw Error();
    const {answer,events,producer}=await response.json();
    const intervalOnly=producer?.answer_method==='unmeasured foot contact';
    if(request.signal.aborted)return;
    const article=document.createElement('article');
    line(article,'strong',question);
    line(article,'p',answer);
    for(const e of events){
      const link=document.createElement('button');
      link.textContent=intervalOnly?'Replay '+e.interval+' · camera '+e.camera:
        'Inspect '+e.interval+' · camera 1 frame '+e.frame+
        (e.other_frame?' and camera 2 frame '+e.other_frame:'');
      link.onclick=()=>{
        const turn=el('turn');
        turn.value=String([...loaded.reviews.keys()][0]);
        display();
        const panel=el('results').querySelector('[data-interval="'+e.interval+'"]');
        panel?.dispatchEvent(intervalOnly?new Event('replay-interval'):new CustomEvent('inspect-frame',{detail:e.frame}));
      };
      article.append(link);
    }
    const citations=events.map(e=>intervalOnly?e.interval+' (marked interval)':e.id+' (camera 1 frame '+e.frame+
      (e.other_frame?', camera 2 frame '+e.other_frame:'')+')').join(', ');
    chatHistory.push({question,answer:citations+' — '+answer});
    el('example-answers').append(article);
    chatForm.reset();status.textContent='';
  }catch{if(!request.signal.aborted)status.textContent='The coach could not answer. Please retry.';}
  finally{if(!request.signal.aborted)submit.disabled=false;}
};

if(location.hash==='#identity-review')load('identity');
