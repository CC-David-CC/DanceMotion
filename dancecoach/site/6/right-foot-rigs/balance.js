const {takes,cameras}={"cameras": ["Fixed", "Side", "RearDiagonal", "Moving", "LowDolly", "HighPan", "Handheld", "WideOrbit"], "takes": [{"clip": "261140081-1", "rig": "mri-baseline", "hold_s": [3.2165, 6.2475000000000005], "peak_error_mm": 5.519217904397378, "camera_intervals_sha256": "c05537f58280eef9489d7658331964459921873e78764528c89f0668abd4b486", "clearance_boundary_frames": [], "rooms": {"studio": {"movie": "261140081-1/mri-baseline/studio/views.mp4", "sha256": "2edaf0bb613da93937223197b70fd9a247f0e2b9580efbb17ede7733f6723c27", "hold_landmark_times": 608, "any_view": 608, "fixed_side": 608, "individual": {"Fixed": 600, "Moving": 298, "Side": 423, "RearDiagonal": 304, "LowDolly": 461, "HighPan": 183, "Handheld": 367, "WideOrbit": 304}}, "rehearsal": {"movie": "261140081-1/mri-baseline/rehearsal/views.mp4", "sha256": "6639906d84f18bed491827152b054b641d3380909ebe9fda8bea38fe1f99bac5", "hold_landmark_times": 608, "any_view": 608, "fixed_side": 304, "individual": {"Fixed": 0, "Moving": 127, "Side": 304, "RearDiagonal": 0, "LowDolly": 600, "HighPan": 145, "Handheld": 402, "WideOrbit": 304}}}}, {"clip": "261140081-1", "rig": "mri-large", "hold_s": [3.2165, 6.255], "peak_error_mm": 6.31409045756285, "camera_intervals_sha256": "1786a50cb9f0d2e96e5602898ca9a851becb027f407e354f22c3e2fb1441e2e3", "clearance_boundary_frames": [], "rooms": {"studio": {"movie": "261140081-1/mri-large/studio/views.mp4", "sha256": "683353264df38fb51c0225d5c660f9835c681fe2b1de10268032d449fbc7f775", "hold_landmark_times": 608, "any_view": 608, "fixed_side": 608, "individual": {"Fixed": 591, "Moving": 301, "Side": 429, "RearDiagonal": 304, "LowDolly": 456, "HighPan": 183, "Handheld": 351, "WideOrbit": 304}}, "rehearsal": {"movie": "261140081-1/mri-large/rehearsal/views.mp4", "sha256": "9fcd81c9c2c693f51194748259c9dd01cc175e2383445b51bee14fba690ad24f", "hold_landmark_times": 608, "any_view": 608, "fixed_side": 304, "individual": {"Fixed": 0, "Moving": 140, "Side": 304, "RearDiagonal": 0, "LowDolly": 602, "HighPan": 150, "Handheld": 447, "WideOrbit": 304}}}}, {"clip": "261140081-1", "rig": "mri-small", "hold_s": [3.2195, 6.2285], "peak_error_mm": 7.210746392931223, "camera_intervals_sha256": "511a5e24e56f13523376f550b2c5ae29dba5772c62802f2982709be6994aabd2", "clearance_boundary_frames": [], "rooms": {"studio": {"movie": "261140081-1/mri-small/studio/views.mp4", "sha256": "4c3b4889981ec8ed708b292c14e5002c90f4fab089273098378b83147eef5e44", "hold_landmark_times": 604, "any_view": 604, "fixed_side": 604, "individual": {"Fixed": 598, "Moving": 298, "Side": 429, "RearDiagonal": 302, "LowDolly": 453, "HighPan": 178, "Handheld": 369, "WideOrbit": 302}}, "rehearsal": {"movie": "261140081-1/mri-small/rehearsal/views.mp4", "sha256": "f8eeba8ffac69fd09fc304d2d1bebc4a1762045cd6f3d36a8ad2f927691f3358", "hold_landmark_times": 604, "any_view": 604, "fixed_side": 302, "individual": {"Fixed": 0, "Moving": 110, "Side": 302, "RearDiagonal": 0, "LowDolly": 600, "HighPan": 142, "Handheld": 391, "WideOrbit": 302}}}}]};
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
