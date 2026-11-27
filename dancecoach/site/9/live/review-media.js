// Encode only snapshots referenced by this answer's marked intervals.
export async function packReviewMedia(events,takes,measureKey){
  const images={}, intervals={};
  async function storeImage(slot,seq,blob){
    const key=slot+'/'+seq;
    if(!images[key]){
      if(blob.type!=='image/jpeg')throw Error('Expected a JPEG camera snapshot.');
      images[key]=await new Promise((resolve,reject)=>{
        const reader=new FileReader();
        reader.onerror=()=>reject(Error('Could not read the camera image.'));
        reader.onload=()=>resolve(reader.result);
        reader.readAsDataURL(blob);
      });
    }
    return key;
  }
  for(const event of events){
    const take=takes[event.id];
    const frames=[];
    for(const f of take.frames){
      if(f.seq<event.first_frame || f.seq>event.last_frame)continue;
      const row={frame:f.seq,time_s:f.time,time_basis:f.timeBasis,image:await storeImage(take.slot,f.seq,f.blob)};
      if(measureKey)row.wrist_measured=!event.reviewer_disputed_wrist && Number.isFinite(f[measureKey]);
      if(f.other){
        const o=f.other;
        row.companion={camera:3-take.slot,frame:o.seq,image:await storeImage(3-take.slot,o.seq,o.blob),
          after_end_ms:o.afterEndMs,gap_ms:o.gap,error_ms:o.error};
      }
      frames.push(row);
    }
    const gaps=[];
    for(const gap of take.gaps??[]){
      if(gap.first<event.first_frame || gap.last>event.last_frame)continue;
      const saved=[];
      for(const {blob,...f} of gap.frames)saved.push({...f,image:await storeImage(3-take.slot,f.frame,blob)});
      gaps.push({first:gap.first,last:gap.last,frames:saved});
    }
    intervals[event.id]={camera:take.slot,frames};
    if(gaps.length)intervals[event.id].gaps=gaps;
  }
  return {format:'dancecoach-review-jpeg-v1',images,intervals};
}
