const clip = document.querySelector('#clip');
const video = document.querySelector('video');
const dialog = document.querySelector('#dialog');
const form = document.querySelector('form');
const status = document.querySelector('[role=status]');
const button = form.querySelector('button');
let turns = [], request, stopAt=null;
const note=document.querySelector('#clip-note'), syntheticNote=note.textContent;
let playbackCheck;
function checkIntervalEnd(){
  if(stopAt===null || video.paused)return;
  if(video.currentTime>=stopAt){
    video.pause();video.currentTime=stopAt;stopAt=null;return;
  }
  playbackCheck=requestAnimationFrame(checkIntervalEnd);
}
video.addEventListener('playing',()=>{cancelAnimationFrame(playbackCheck);checkIntervalEnd();});
video.addEventListener('pause',()=>cancelAnimationFrame(playbackCheck));

function openClip() {
  request?.abort();
  const recorded=['jacks','plie','pair','crossing','edges'].includes(clip.value);
  stopAt=null;
  note.textContent=recorded ? 'Play the recording, then ask how many wrist raises have finished or ask to see the second one. Camera estimates are sampled five times per second.' : syntheticNote;
  document.querySelector('#credit').hidden=clip.value!=='jacks';
  document.querySelector('#plie-credit').hidden=clip.value!=='plie';
  document.querySelector('#pair-credit').hidden=!['pair','crossing'].includes(clip.value);
  document.querySelector('#edge-credit').hidden=clip.value!=='edges';
  if(clip.value==='edges')note.textContent='Watch two copies of one performer at opposite edges. Cyan dots mark estimated left-arm joints and yellow dots mark right-arm joints. Pause and ask which performer the camera picked up.';
  if(clip.value==='pair')note.textContent='Watch two recorded performers side by side. The colored dots show the arm landmarks found at each sample. Ask when tracking broke or whether the extra crop search recovered the missed performer. The overlay shows the full-frame detector.';
  if(clip.value==='crossing')note.textContent='The jumping-jack performer passes behind the ballet dancer in this composite. The dots are camera estimates. Ask whether both detected poses belong to different performers at 1.30 seconds.';
  if(clip.value==='plie')note.textContent='Play the ballet recording, then ask when the hips appeared lowest or ask to replay the bend. Bend depth is measured against this dancer’s own upright hip-to-knee length in the front view.';
  form.querySelector('textarea').placeholder=['pair','edges'].includes(clip.value)?'Did the detector find both people in this frame?':clip.value==='plie'?'When did the hips appear lowest?':'Is the right wrist above the shoulder now?';
  video.setAttribute('aria-label',recorded?'Recorded front view':'Moving camera at left and fixed camera at right');
  video.src=recorded?clip.value+'.mp4':'../8/'+clip.value+'.mp4';
  turns=[]; dialog.replaceChildren(); status.textContent=''; button.disabled=false;
}
if(['#jacks','#plie','#pair','#crossing','#edges'].includes(location.hash))clip.value=location.hash.slice(1);
clip.onchange=openClip;
openClip();
form.onsubmit=async event => {
  event.preventDefault();
  const field=form.querySelector('textarea'), question=field.value.trim();
  if (!question || video.readyState<2) return;
  const session_s=['jacks','plie','pair','crossing','edges'].includes(clip.value) ? video.currentTime : Math.min(video.duration, (Math.floor(50*video.currentTime)+1)/50);
  const history=turns.filter(t=>t.session_s<=session_s).slice(-4);
  request=new AbortController();
  const signal=request.signal, start=performance.now();
  button.disabled=true; status.textContent='Reading observations…';
  try {
    const response=await fetch('../replay-chat',{method:'POST',signal,headers:{'Content-Type':'application/json'},
      body:JSON.stringify({clip:clip.value,question,session_s,history})});
    if (!response.ok) throw Error();
    const reply=await response.json();
    if (signal.aborted) return;
    const delay=(performance.now()-start)/1000;
    const article=document.createElement('article');
    for (const [tag,text] of [['strong',question],['p',reply.answer]]) {
      const node=document.createElement(tag); node.textContent=text; article.append(node);
    }
    for (const e of reply.events) {
      const seek=document.createElement('button');
      seek.textContent='See '+e.capture_s.toFixed(2)+' s';
      if(e.end_s!==undefined)seek.textContent='Replay '+(e.label??(e.side+' raise '+e.repetition))+' · '+e.capture_s.toFixed(2)+'–'+e.end_s.toFixed(2)+' s';
      seek.onclick=()=>{
        video.pause();stopAt=e.end_s??null;
        video.currentTime=['jacks','plie','pair','crossing','edges'].includes(clip.value)?e.capture_s:(e.frame-.75)/50;
        if(stopAt!==null)video.play().catch(()=>{stopAt=null;});
      };
      article.append(seek);
    }
    const timing=document.createElement('p');
    const age=reply.latest_capture_s===null ? 'Awaiting first sample' :
      'Newest observation was '+Math.round((session_s-reply.latest_capture_s)*1000)+' ms old';
    timing.textContent='Asked at '+session_s.toFixed(2)+' s · '+age+' at question time · Reply took '+delay.toFixed(2)+' s';
    article.append(timing);dialog.append(article);
    turns.push({question,answer:reply.answer,session_s});field.value='';status.textContent='';
  } catch {if (!signal.aborted) status.textContent='Could not retrieve an answer. Please retry.';}
  finally {if (!signal.aborted) button.disabled=false;}
};
