const form = document.querySelector('form');
const transcript = document.querySelector('#history');
const player = document.querySelector('video');
const statusLine = document.querySelector('#status');
const key = 'dancecoach.lab.motion-trials.v2';
let turns = JSON.parse(sessionStorage.getItem(key) || '[]');
function display(turn) {
  const article = document.createElement('article');
  const question = document.createElement('strong');
  question.textContent = turn.question;
  const answer = document.createElement('p');
  answer.textContent = turn.answer;
  article.append(question, answer);
  for (const event of turn.events) {
    if (event.video === 'wrist-hold/equal/') {
      const link=document.createElement('a'), paragraph=document.createElement('p');
      link.href=event.video+'?'+new URLSearchParams({window:event.window});
      link.textContent=event.take+' · '+event.producer+' · '+event.start_s.toFixed(2)+'–'+event.end_s.toFixed(2)+' s';
      paragraph.append(link);article.append(paragraph);continue;
    }
    if (event.video === 'wrist-hold/') {
      const link=document.createElement('a'), paragraph=document.createElement('p');
      link.href='wrist-hold/?'+new URLSearchParams({take:event.take,sample:event.sample});
      link.textContent='Inspect '+event.take+' at '+event.start_s.toFixed(2)+' s';
      paragraph.append(link);article.append(paragraph);
      continue;
    }
    if (event.video === 'heel-rise/') {
      const link = document.createElement('a');
      link.href = 'heel-rise/?' + new URLSearchParams({scale:event.scale, frame:event.frame}) + '#rig-' + event.scale;
      link.textContent = 'Inspect ' + event.subject + ' at ' + event.simulation_time_s + ' s';
      const paragraph = document.createElement('p');
      paragraph.append(link);
      article.append(paragraph);
      continue;
    }
    if (event.video === 'confirmed-raise/') {
      const link = document.createElement('a');
      link.href = event.video;
      link.textContent = `Replay both cameras · ${event.start_s.toFixed(2)}–${event.end_s.toFixed(2)} s`;
      article.append(link);
      continue;
    }
    if(event.video==='wrist-camera-pairs/'){
      const link=document.createElement('a');
      const params=new URLSearchParams({pair:event.camera_pair,model:event.model,sample:event.sample});
      link.href='wrist-camera-pairs/#'+params;
      link.textContent=event.label+' · '+event.start_s.toFixed(2)+' s';
      article.append(link);continue;
    }
    if(event.video==='walk-turn/'){
      const link=document.createElement('a');link.href='walk-turn/#frame='+event.frame;
      link.textContent='Inspect five camera views at '+event.end_s.toFixed(2)+' s';article.append(link);continue;
    }
    if (['wave-opposite-view.mp4','wave-483-tracking.mp4','arm-reference-basics.mp4','com-ankle-basics.mp4','right-raise-hold.mp4','bank914-wrist-overlay.mp4','bank914-torso.mp4','actuated-hold-camera.mp4','wave-hold-6.mp4','wave-hold-18.mp4','planted-wave-flow.mp4','planted-wave-wrist-intervals.mp4','right-cuff-wave914small.mp4','right-cuff-right912small.mp4','room-transfer-right912small.mp4','room-transfer-wave914small.mp4','mirrored-three-build-wave.mp4','ankle-duration-rgb-comparison.mp4','constrained-left-dwell-retry.mp4','constrained-ankles-left.mp4','constrained-ankles-right.mp4','prompted-ankles-left.mp4','prompted-ankles-right.mp4','balance-left-1-two-views.mp4','balance-right-1-two-views.mp4','upright-hold-two-views.mp4','stance-pressure-lift.mp4','walk-turn/actuated.mp4','walk-turn/first-step.mp4', 'proportioned-basics-d675.mp4', 'proportioned-basics-d675-transfer.mp4', 'proportioned-basics.mp4', 'wave-torso-compensation.mp4', 'wave-wrist-diagnosis.mp4', 'overhead-arm-path.mp4', 'overhead-arm-path-larger.mp4', 'overhead-arm-path-bank-one.mp4', 'overhead-arm-path-right-control.mp4', 'overhead-elbow-detector.mp4', 'overhead-elbow-detector-larger.mp4', 'overhead-elbow-detector-bank-one.mp4', 'overhead-stereo-peaks.mp4', 'overhead-stereo-peaks-larger.mp4', 'overhead-local-patches.mp4', 'overhead-local-patches-larger.mp4', 'overhead-rgb-observer.mp4', 'overhead-camera-height.mp4', 'overhead-transfer-suite.mp4', 'overhead-retarget.mp4', 'proportioned-fresh-bank.mp4', 'wave-support-lean.mp4', 'proportioned-wave.mp4', 'two-size-wave-tracking.mp4', 'two-size-reach-refined.mp4', 'wave-balance-comparison.mp4', 'frozen-basic-bank.mp4', 'two-size-open-arms.mp4', 'bend-human-plain.mp4', 'raise-left-synchronized.mp4', 'raise-right-synchronized.mp4', 'alternating-raises.mp4', 'paired-raises.mp4', 'alternating-raises-50hz.mp4', 'paired-raises-50hz.mp4', 'stand-control-50hz.mp4', 'short-wave-50hz.mp4', 'long-wave-50hz.mp4'].includes(event.video)) {
      const link = document.createElement('a');
      link.href = event.video + '#t=' + event.start_s + ',' + event.end_s;
      link.textContent = event.label + ' · ' + event.start_s + '–' + event.end_s + ' s ';
      if(['wave-opposite-view.mp4','wave-483-tracking.mp4','arm-reference-basics.mp4','com-ankle-basics.mp4','right-raise-hold.mp4','bank914-wrist-overlay.mp4','bank914-torso.mp4','actuated-hold-camera.mp4','wave-hold-6.mp4','wave-hold-18.mp4','planted-wave-flow.mp4','planted-wave-wrist-intervals.mp4','right-cuff-wave914small.mp4','right-cuff-right912small.mp4','room-transfer-right912small.mp4','room-transfer-wave914small.mp4','mirrored-three-build-wave.mp4','ankle-duration-rgb-comparison.mp4','constrained-left-dwell-retry.mp4','constrained-ankles-left.mp4','constrained-ankles-right.mp4','prompted-ankles-left.mp4','prompted-ankles-right.mp4','balance-left-1-two-views.mp4','balance-right-1-two-views.mp4','upright-hold-two-views.mp4','stance-pressure-lift.mp4','proportioned-basics-d675.mp4', 'proportioned-basics-d675-transfer.mp4', 'proportioned-basics.mp4', 'wave-torso-compensation.mp4', 'wave-wrist-diagnosis.mp4', 'overhead-arm-path.mp4', 'overhead-arm-path-larger.mp4', 'overhead-arm-path-bank-one.mp4', 'overhead-arm-path-right-control.mp4', 'overhead-elbow-detector.mp4', 'overhead-elbow-detector-larger.mp4', 'overhead-elbow-detector-bank-one.mp4', 'overhead-stereo-peaks.mp4', 'overhead-stereo-peaks-larger.mp4', 'overhead-local-patches.mp4', 'overhead-local-patches-larger.mp4', 'overhead-rgb-observer.mp4', 'overhead-camera-height.mp4', 'overhead-transfer-suite.mp4', 'overhead-retarget.mp4', 'proportioned-fresh-bank.mp4', 'wave-support-lean.mp4', 'proportioned-wave.mp4', 'two-size-wave-tracking.mp4', 'two-size-reach-refined.mp4','walk-turn/actuated.mp4','walk-turn/first-step.mp4'].includes(event.video)){
        link.onclick=e=>{
          if(e.ctrlKey || e.metaKey || e.shiftKey || e.altKey)return;
          e.preventDefault();
          let replay=article.querySelector('video');
          if(!replay){
            replay=document.createElement('video');replay.controls=true;replay.playsInline=true;
            replay.style.maxWidth='100%';replay.style.display='block';
            article.append(replay);
          }
          replay.pause();replay.setAttribute('aria-label',event.label);
          replay.onloadedmetadata=()=>{replay.currentTime=event.start_s;};
          replay.src=link.href;replay.load();
        };
      }
      article.append(link);
      continue;
    }
    const button = document.createElement('button');
    button.textContent = event.label + ' · ' + event.start_s + ' s';
    button.onclick = () => { const frame = document.querySelector('#frame'); frame.value = event.frame; frame.dispatchEvent(new Event('input')); };
    article.append(button);
  }
  transcript.append(article);
}
turns.forEach(display);
form.onsubmit = async e => {
  e.preventDefault();
  const question = form.querySelector('textarea').value.trim();
  if (!question) return;
  const button = form.querySelector('button');
  button.disabled = true;
  statusLine.textContent = 'Reading the trial measurements…';
  try {
    const result = await fetch('../lab-chat', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,history:turns.slice(-4).map(turn=>({question:turn.question,answer:[...new Set(turn.events.map(e=>e.session))].join(', ')+' — '+turn.answer}))})});
    if (!result.ok) throw Error();
    const turn = {question, ...await result.json()};
    display(turn); turns.push(turn);
    sessionStorage.setItem(key,JSON.stringify(turns)); form.reset(); statusLine.textContent = '';
  } catch {statusLine.textContent = 'The coach could not answer. Please retry.';}
  finally {button.disabled = false;}
};

if (new URLSearchParams(location.search).get('ask') === 'confirmed-raise') {
  const question = form.querySelector('textarea');
  question.value = 'When did both oblique cameras confirm the third-rig dancer’s left wrist cleared the shoulder?';
  question.focus();
}

if (new URLSearchParams(location.search).get('ask') === 'heel-rise') {
  const question = form.querySelector('textarea');
  question.value = 'During the powered heel rise, how high were the shorter dancer’s heels at 3.02 seconds, and how much load was on each forefoot?';
  question.focus();
}

if (new URLSearchParams(location.search).get('ask') === 'wrist-hold') {
  const field=form.querySelector('textarea');
  field.value='In the rotated-camera three-sample wrist hold comparison, did the dancer really hold the right wrist higher on the retry? Show the evidence from both takes.';
  field.focus();
}

if (new URLSearchParams(location.search).get('ask') === 'equal-hold') {
  const field=form.querySelector('textarea');
  field.value='In the equal-duration 0.40 second test at 5 Hz, how much higher or lower was the modeled right wrist hold on the retry, in arm lengths? Show the model-selected time intervals for both takes.';
  field.focus();
}
