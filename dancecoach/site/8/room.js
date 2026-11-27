const el = id => document.getElementById(id);
const video = document.querySelector('video');
const canvas = document.querySelector('canvas');
const ctx = canvas.getContext('2d');
const frame = el('frame');
const clip = el('clip');
const status = document.querySelector('[role=status]');
let data, loadId = 0, callback;

function draw(index) {
  if (!data) return;
  const i = Math.min(data.times.length - 1, Math.max(0, index));
  frame.value = i + 1;
  el('time').textContent = 'Frame ' + (i+1) + ' of ' + data.times.length + ' · ' + data.times[i].toFixed(2) + ' s';
  if(el('projection').value==='moving-image'){
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if(video.readyState<2 || video.seeking)return;
    const size=canvas.height, left=(canvas.width-size)/2;
    ctx.drawImage(video,0,0,320,320,left,0,size,size);
    data.moving_overlay_px[i].forEach(([u,v],j)=>{
      const x=left+u*size/320,y=v*size/320;
      ctx.strokeStyle=j<6?'#c990cd':j%2===0?'#6de1d1':'#ffb16b';
      ctx.lineWidth=2;
      if(j<6)ctx.strokeRect(x-4,y-4,8,8);
      else{
        ctx.beginPath();
        if(j<8)ctx.arc(x,y,5,0,2*Math.PI);
        else{ctx.moveTo(x-6,y);ctx.lineTo(x+6,y);ctx.moveTo(x,y-6);ctx.lineTo(x,y+6);}
        ctx.stroke();
      }
    });
    return;
  }
  const plan = el('projection').value === 'plan';
  const project = ([x,y,z]) => plan ? [390 + x*63, 295-z*58] : [380+x*155, 170+y*155];
  const path = (points,color,width=1) => {
    ctx.beginPath();
    points.map(project).forEach(([x,y],n) => n ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.strokeStyle=color; ctx.lineWidth=width; ctx.stroke();
  };
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const joints = data.joints[i];
  if (plan) {
    path(data.moving,'#73879a',2);
    for (const [name,position] of [['Fixed',data.fixed],['Moving',data.moving[i]]]) {
      path([position,joints[0]],'#465762');
      const [x,y] = project(position);
      ctx.fillStyle='#f2eee6'; ctx.fillRect(x-4,y-4,8,8);
      ctx.font='18px system-ui'; ctx.fillText(name,x+8,y+6);
    }
  }
  ctx.fillStyle='#c990cd';
  for (const p of data.markers) {
    const [x,y] = project(p); ctx.fillRect(x-3,y-3,6,6);
  }
  path(joints.slice(0,2),'#8ea1b1',2);
  ['#6de1d1','#ffb16b'].forEach((color,s) => {
    path([joints[s],joints[s+2]],color,2);
    const [sx,sy] = project(joints[s]);
    ctx.fillStyle=color; ctx.beginPath(); ctx.arc(sx,sy,4,0,Math.PI*2); ctx.fill();
    const [x,y] = project(joints[s+2]);
    ctx.strokeStyle=color; ctx.beginPath(); ctx.moveTo(x-5,y); ctx.lineTo(x+5,y);
    ctx.moveTo(x,y-5); ctx.lineTo(x,y+5); ctx.stroke();
  });
}

function updateAt(t) { draw(Math.floor(t*50+1e-5)); }
async function load() {
  const id = ++loadId;
  if (callback != null && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(callback);
  video.pause(); data=null; frame.disabled=true;
  ctx.clearRect(0,0,canvas.width,canvas.height); el('time').textContent='';
  const name=clip.value;
  video.src=name+'.mp4';
  status.textContent='Loading session…';
  try {
    const response=await fetch(name+'.json');
    if (!response.ok) throw Error();
    const result=await response.json();
    if (id!==loadId) return;
    data=result; frame.max=data.times.length; frame.disabled=false;
    updateAt(video.currentTime); status.textContent='';
    function presented(_, metadata) {
      if (id!==loadId) return;
      if (!video.seeking) updateAt(video.paused ? video.currentTime : metadata.mediaTime);
      callback=video.requestVideoFrameCallback(presented);
    }
    if (video.requestVideoFrameCallback) callback=video.requestVideoFrameCallback(presented);
  } catch {
    if (id===loadId) status.textContent='Could not load the session measurements.';
  }
}
frame.oninput=() => {
  video.pause();
  const i=Number(frame.value)-1;
  video.currentTime=(i+.25)/50;
  draw(i);
};
video.onseeked=() => updateAt(video.currentTime);
video.ontimeupdate=() => { if (!video.requestVideoFrameCallback) updateAt(video.currentTime); };
video.onerror=() => { status.textContent='Could not play the session video.'; };
el('projection').onchange=() => draw(Number(frame.value)-1);
clip.onchange=load;
load();

el('floor-method').onchange=()=>{
  const tracked=el('floor-method').value==='rgb';
  const prefix=tracked?'rgb-':'';
  el('floor-image').src=prefix+'recovered-floor.png';
  el('floor-report').href=prefix+'floor-appearance.json';
  el('floor-score').textContent=tracked ?
    'Tracked tile corners covered 73.4% of the visible lower floor with a mean color error of 0.70 on a 0–255 scale.' :
    'Supplied poses covered 73.6% of the visible lower floor with a mean color error of 0.26 on a 0–255 scale.';
};
