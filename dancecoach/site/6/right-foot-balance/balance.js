const {takes,cameras}={"cameras": ["Fixed", "Side", "RearDiagonal", "Moving", "LowDolly", "HighPan", "Handheld", "WideOrbit"], "takes": [{"clip": "261140081-1", "rig": "mri-baseline", "hold_s": [3.2165, 6.2595], "peak_error_mm": 5.352360291843603, "camera_intervals_sha256": "620ce762d56b0b4b92d43e3d5117c11a49ccafab0cfc542e1a065ab1c9535563", "clearance_boundary_frames": [], "rooms": {"studio": {"movie": "261140081-1/mri-baseline/studio/views.mp4", "sha256": "61a62a44fa0931c143e2457ea6f43d51c580d8a89849cf73bf395d1a2ccfe254", "hold_landmark_times": 608, "any_view": 608, "fixed_side": 608, "individual": {"Fixed": 600, "Moving": 298, "Side": 423, "RearDiagonal": 304, "LowDolly": 461, "HighPan": 183, "Handheld": 367, "WideOrbit": 304}}, "rehearsal": {"movie": "261140081-1/mri-baseline/rehearsal/views.mp4", "sha256": "23fb2ec969dae9f6aa56f1836db994b4ef8404457f56095186a86dc825d2f56c", "hold_landmark_times": 608, "any_view": 608, "fixed_side": 304, "individual": {"Fixed": 0, "Moving": 127, "Side": 304, "RearDiagonal": 0, "LowDolly": 601, "HighPan": 145, "Handheld": 400, "WideOrbit": 304}}}}]};
const $=id=>document.getElementById(id);
const clip=$('clip'),rig=$('rig'),room=$('room'),camera=$('camera'),video=$('video');
function fill(select,items,label=x=>x){for(const value of new Set(items)) select.add(new Option(label(value),value));}
fill(clip,takes.map(t=>t.clip),id=>'Take '+id.split('-').pop());
function fillRigs(){const previous=rig.value;rig.replaceChildren();
  fill(rig,takes.filter(t=>t.clip===clip.value).map(t=>t.rig),s=>s.replace('mri-',''));
  if([...rig.options].some(o=>o.value===previous))rig.value=previous;}
fillRigs();
fill(room,Object.keys(takes[0].rooms));fill(camera,['All views',...cameras]);
function take(){return takes.find(t=>t.clip===clip.value && t.rig===rig.value)}
let desiredPlay=true, desiredTime=0;
function change(){const t=take(); if(video.readyState>=1)desiredTime=video.currentTime;
  $('error').textContent='';video.src=t.rooms[room.value].movie;
  $('metric').textContent='Verified one-leg hold '+t.hold_s.map(x=>x.toFixed(2)).join('–')+' s · Maximum joint error '+t.peak_error_mm.toFixed(2)+' mm';}
clip.onchange=()=>{fillRigs();change();};
for(const select of [rig,room])select.onchange=change;
camera.onchange=()=>{const i=cameras.indexOf(camera.value);$('frame').classList.toggle('single',i>=0);
  video.style.left=i<0?'0':(-100*(i%4))+'%';video.style.top=i<0?'0':(-100*Math.floor(i/4))+'%';};
video.onloadedmetadata=()=>{video.currentTime=Math.min(desiredTime,10);if(desiredPlay)video.play().catch(()=>{});else video.pause();};
video.onplay=()=>$('play').textContent='Pause';video.onpause=()=>$('play').textContent='Play';
video.ontimeupdate=()=>{$('seek').value=video.currentTime;$('time').textContent=video.currentTime.toFixed(2)+' s';};
video.onerror=()=>$('error').textContent='Could not play '+take().rooms[room.value].movie;
$('play').onclick=()=>{desiredPlay=video.paused;if(desiredPlay)video.play();else video.pause();};
$('seek').oninput=e=>video.currentTime=Number(e.target.value);
$('hold').onclick=()=>{video.currentTime=Math.ceil(take().hold_s[0]*50)/50;};
change();
