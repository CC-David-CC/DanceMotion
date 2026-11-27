const trial=document.querySelector('#mark-wrist');
const canvases=[...trial.querySelectorAll('canvas')];
const reveal=trial.querySelector('[data-reveal]');
const next=trial.querySelector('[data-next]');
const save=trial.querySelector('[data-save]');
const status=trial.querySelector('[role=status]');
const frames=[55,145,215], cameras=['cam-0488','cam-0662'];
const attempts=[];
let index=0, images=[], marks=[], refs=null, locked=true, loading=false;

function draw(i){
  const c=canvases[i], ctx=c.getContext('2d');
  ctx.drawImage(images[i],0,0);
  if(marks[i]){
    const [x,y]=marks[i].xy;
    ctx.strokeStyle='yellow';ctx.lineWidth=2;ctx.beginPath();
    ctx.moveTo(x-6,y);ctx.lineTo(x+6,y);ctx.moveTo(x,y-6);ctx.lineTo(x,y+6);ctx.stroke();
  }
  if(refs){
    const [x,y]=refs[i].right_wrist_px;
    ctx.strokeStyle='cyan';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,6,0,2*Math.PI);ctx.stroke();
  }
}
async function load(){
  if(loading)return;
  loading=true;locked=true;reveal.disabled=true;next.hidden=true;
  status.textContent='Loading camera views…';
  try{
    const pair=await Promise.all(cameras.map(async camera=>{
      const image=new Image();image.src=new URL(frames[index]+'-'+camera+'.jpg',import.meta.url);
      await image.decode();return image;
    }));
    images=pair;marks=[null,null];refs=null;
    canvases.forEach((c,i)=>{c.width=images[i].width;c.height=images[i].height;draw(i);});
    status.textContent='Pose '+(index+1)+' of '+frames.length+'. Place both wrist marks.';
    locked=false;
  }catch{images=[];status.textContent='Camera views unavailable. Close and reopen to retry.';}
  finally{loading=false;}
}
function mark(i,x,y,input){
  if(locked)return;
  const c=canvases[i],rect=c.getBoundingClientRect();
  marks[i]={xy:[Math.max(0,Math.min(c.width-1,x)),Math.max(0,Math.min(c.height-1,y))],
            input,display_css_px:[rect.width,rect.height]};
  draw(i);reveal.disabled=!marks.every(Boolean);
  status.textContent=reveal.disabled?'Place a mark in the other view.':'Both marks ready. Adjust them or reveal the wrist positions.';
}
canvases.forEach((c,i)=>{
  c.style.cssText='width:480px;max-width:100%;height:auto;cursor:crosshair;padding:0;border:0';
  c.onpointerdown=e=>{
    const r=c.getBoundingClientRect();
    mark(i,(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height,e.pointerType);
  };
  c.onkeydown=e=>{
    const step=e.shiftKey?10:1;
    const delta={ArrowDown:[0,step],ArrowUp:[0,-step],ArrowLeft:[-step,0],ArrowRight:[step,0]}[e.key];
    if(!delta || locked)return;
    e.preventDefault();const [x,y]=marks[i]?.xy??[c.width/2,c.height/2];
    mark(i,x+delta[0],y+delta[1],'keyboard');
  };
});
reveal.onclick=async()=>{
  if(locked || !marks.every(Boolean))return;
  locked=true;reveal.disabled=true;
  try{
    const response=await fetch(new URL(frames[index]+'.json',import.meta.url));
    if(!response.ok)throw Error();
    refs=await response.json();
    const measurements=refs.map((ref,i)=>{
      const [x,y]=ref.right_wrist_px;
      return {...ref,...marks[i],error_px:Math.hypot(marks[i].xy[0]-x,marks[i].xy[1]-y)};
    });
    attempts.push({frame:frames[index],video_s:frames[index]/50,measurements});
    canvases.forEach((_,i)=>draw(i));
    status.textContent=measurements.map(m=>m.camera.replace('cam-0','Camera ')+' error '+m.error_px.toFixed(1)+' px').join(' · ')+'. Cyan shows the simulated wrist.';
    next.hidden=index===frames.length-1;save.hidden=false;
  }catch{locked=false;refs=null;reveal.disabled=false;status.textContent='Reference unavailable. Retry the reveal.';}
};
next.onclick=()=>{index++;void load();};
save.onclick=()=>{
  const record={trial:'DanceCoach raise 471 two-view wrist marks v1',units:'source image pixels',attempts};
  const url=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='dancecoach-wrist-marks.json';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
trial.addEventListener('toggle',()=>{if(trial.open && !images.length)void load();});
