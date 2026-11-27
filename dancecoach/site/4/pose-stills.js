import {drawArmPoints} from '../9/live/inspect-pose.js';

// Decode in a separate player so comparing images preserves the main playhead.
export async function poseStills(src,endpoints){
  const player=document.createElement('video');
  player.preload='auto';player.muted=true;player.playsInline=true;
  function ready(name,action){
    return new Promise((resolve,reject)=>{
      const timeout=setTimeout(()=>finish(false),12000);
      const done=()=>finish(true),fail=()=>finish(false);
      function finish(ok){
        clearTimeout(timeout);player.removeEventListener(name,done);player.removeEventListener('error',fail);
        if(ok)resolve();else reject(Error('Could not load the selected recording frames.'));
      }
      player.addEventListener(name,done);player.addEventListener('error',fail);
      action();
    });
  }
  try{
    await ready('loadeddata',()=>{player.src=src;});
    const figures=[];
    for(const {row,number} of endpoints){
      if(player.currentTime!==row.time_s)await ready('seeked',()=>{player.currentTime=row.time_s;});
      const figure=document.createElement('figure'),caption=document.createElement('figcaption'),canvas=document.createElement('canvas');
      canvas.width=player.videoWidth;canvas.height=player.videoHeight;canvas.style.maxWidth='100%';
      canvas.getContext('2d').drawImage(player,0,0);
      drawArmPoints(canvas,row.pose_sample.candidates[number-1]);
      caption.textContent=row.time_s.toFixed(3)+' s · pose '+number;
      figure.append(canvas,caption);figures.push(figure);
    }
    return figures;
  }finally{player.removeAttribute('src');player.load();}
}
