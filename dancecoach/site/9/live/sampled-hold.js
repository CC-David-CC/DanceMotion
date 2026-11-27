// Shortest qualifying prefix at each start suffices: adding samples can only lower the minimum.
export function highestSampledHold(frames,measure){
  let best=null;
  for(let start=0;start<frames.length;start++){
    let level=Infinity;
    const first=frames[start];
    for(let end=start;end<frames.length;end++){
      const frame=frames[end], prior=frames[end-1];
      if(frame.timeBasis!=='phone sampling' || !Number.isFinite(frame.draw_ms) ||
         !Number.isFinite(frame[measure]))break;
      if(end>start && (frame.seq!==prior.seq+1 || frame.draw_ms<=prior.draw_ms ||
         frame.draw_ms-prior.draw_ms>400 || frame.cameraSource!==prior.cameraSource ||
         frame.imageOrientation!==prior.imageOrientation))break;
      level=Math.min(level,frame[measure]);
      const span=frame.draw_ms-first.draw_ms;
      if(span>=400 && end>=start+2){
        if(!best || level>best.level)best={start,end,span,level};
        break;
      }
    }
  }
  return best;
}
