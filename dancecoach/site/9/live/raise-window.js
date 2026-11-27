// Bracket completed raises from one person's projected arm length and phone clock.
export function completedRaises(frames,side){
  const events=[];
  let before=null,highCount=0,peak=null,previous=null;
  for(const frame of frames){
    const height=frame.rises[side];
    if(!Number.isFinite(height) || !Number.isFinite(frame.draw_ms) ||
       !Number.isFinite(frame.clock_error_ms) || frame.clock_error_ms<0){
      previous=before=peak=null;
      highCount=0;
      continue;
    }
    if(!previous || previous.seq+1!==frame.seq || frame.source!==previous.source ||
       frame.orientation!==previous.orientation || frame.draw_ms<=previous.draw_ms ||
       frame.draw_ms-previous.draw_ms+frame.clock_error_ms+previous.clock_error_ms>1500){
      before=peak=null;
      highCount=0;
    }
    if(height<=0){
      if(before && highCount>=2)events.push({before,peak,returned:frame});
      before=frame;peak=null;highCount=0;
    }else if(before && height>=.1){
      highCount++;
      if(!peak || height>peak.rises[side])peak=frame;
    }
    previous=frame;
  }
  return events;
}
