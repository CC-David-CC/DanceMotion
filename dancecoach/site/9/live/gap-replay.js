// A gap is bounded by two consecutive samples of the primary camera.
export function insideGap(left, right, sample){
  const timed=r=>r && Number.isFinite(r.draw_ms) && Number.isFinite(r.clock_error_ms) && r.clock_error_ms>=0;
  return timed(left) && timed(right) && timed(sample) && right.draw_ms-left.draw_ms>1500 &&
    left.draw_ms+left.clock_error_ms<sample.draw_ms-sample.clock_error_ms &&
    sample.draw_ms+sample.clock_error_ms<right.draw_ms-right.clock_error_ms;
}

export function addGapReplay(parent,camera,gap,load,afterDraw){
  const box=document.createElement('div'),play=document.createElement('button');
  box.className='gap-replay';
  const frames=gap.frames,slider=document.createElement('input'),canvas=document.createElement('canvas');
  const caption=document.createElement('p');
  slider.type='range';slider.min=0;slider.max=frames.length-1;slider.value=0;
  slider.setAttribute('aria-label','Camera '+camera+' snapshots during gap');
  const title='Play camera '+camera+' during gap between camera '+(3-camera)+' frames '+gap.first+' and '+gap.last;
  play.type='button';play.textContent=title;
  canvas.hidden=true;
  let generation=0,playing=false,timer;
  function stop(){generation++;playing=false;clearTimeout(timer);play.textContent=title;}
  async function show(index){
    const token=++generation,frame=frames[index];
    slider.value=index;
    try{
      const bitmap=await createImageBitmap(await load(frame));
      try{
        if(token!==generation || !box.isConnected)return;
        canvas.width=bitmap.width;canvas.height=bitmap.height;canvas.hidden=false;
        canvas.getContext('2d').drawImage(bitmap,0,0);
      }finally{bitmap.close();}
      const label='Camera '+camera+' frame '+frame.frame;
      canvas.setAttribute('aria-label',label);
      afterDraw?.(canvas,frame);
      caption.textContent=label+' · room time '+(frame.draw_ms/1000).toFixed(3)+' s (±'+Math.ceil(frame.clock_error_ms)+' ms)';
      if(playing && index+1<frames.length){
        timer=setTimeout(()=>show(index+1),frames[index+1].draw_ms-frame.draw_ms);
      }else stop();
    }catch{if(token===generation){stop();canvas.hidden=true;caption.textContent='Could not decode this camera snapshot.';}}
  }
  play.onclick=()=>{
    if(playing){stop();return;}
    playing=true;play.textContent='Pause camera '+camera;
    show(+slider.value===frames.length-1?0:+slider.value);
  };
  slider.oninput=()=>{stop();show(+slider.value);};
  box.append(play,slider,caption,canvas);parent.append(box);
}
