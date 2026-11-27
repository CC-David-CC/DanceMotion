export function appendWristSpacing(article,kind,camera,frames,inspect){
  const valid=frames.filter(f=>f.measured);
  if(valid.length<2)return;
  let widest=1;
  for(let i=2;i<valid.length;i++){
    if(valid[i].time-valid[i-1].time>valid[widest].time-valid[widest-1].time)widest=i;
  }
  const first=valid[widest-1],last=valid[widest];
  const details=document.createElement('details'),label=document.createElement('summary');
  label.textContent='Inspect '+kind+' wrist measurement spacing';
  details.append(label);
  const description=document.createElement('p');
  const basis=first.timeBasis===last.timeBasis?first.timeBasis:'mixed phone sampling and laptop retrieval';
  description.textContent='Longest interval between successive usable wrist measurements: '+
    (last.time-first.time).toFixed(2)+' s ('+basis+' times). Movement between those measurements is unresolved.';
  const retained=frames.filter(f=>f.seq>first.seq && f.seq<last.seq).length;
  const missing=last.seq-first.seq-1-retained;
  description.textContent+=' Between these frames, '+retained+' retained snapshot'+(retained===1?' lacked':'s lacked')+
    ' a usable wrist measurement and '+missing+' camera sequence number'+(missing===1?' was':'s were')+' missing from the interval.';
  details.append(description);
  for(const f of [first,last]){
    const button=document.createElement('button');
    button.type='button';
    button.textContent='Inspect camera '+camera+' frame '+f.seq+' at '+f.time.toFixed(2)+' s';
    button.onclick=()=>inspect(f.seq);
    details.append(button);
  }
  article.append(details);
}
