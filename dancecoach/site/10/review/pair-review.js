import {pairCameraSamples} from '../../9/live/pair-camera-samples.js';

export function pairReview(review,event,primaryRows,otherRows,stop,seek){
  const panel=document.createElement('details');
  const summary=document.createElement('summary');
  summary.textContent='Review dancer identity in these two images';
  panel.append(summary);
  panel.ontoggle=()=>{if(panel.open)stop();};
  const form=document.createElement('form');
  panel.append(form);
  const side=review.criterion?.side;
  function choice(label,options){
    const field=document.createElement('label'),select=document.createElement('select');
    field.textContent=label+' ';
    select.required=true;
    select.add(new Option('Choose',''));
    for(const value of options)select.add(new Option(value,value));
    field.append(select);form.append(field);
    return select;
  }
  const identity=choice('Do both images show the intended dancer?', ['Same dancer','Different dancers','Cannot tell']);
  const wrist=[event.camera,3-event.camera].map(camera=>choice('Camera '+camera+' · '+side+' wrist', ['Visible','Hidden','Cannot tell']));
  const save=document.createElement('button');
  save.textContent='Download pair review';form.append(save);
  const pairs=new Map(pairCameraSamples(primaryRows,otherRows).map(([a,b])=>[a.frame,[a,b]]));
  const uniqueIds=rows=>new Set(rows.map(r=>r.frame)).size===rows.length;
  const valid=uniqueIds(primaryRows) && uniqueIds(otherRows) && ['left','right'].includes(side);
  const scope={protocol:review.protocol,room_id:review.timing.room_id,turn_id:review.timing.turn_id,
    interval:event.id,first_frame:event.first_frame,last_frame:event.last_frame,wrist_side:side};
  function separation([a,b]){
    return Math.abs(a.draw_ms-b.draw_ms)+a.clock_error_ms+b.clock_error_ms;
  }
  const importer=document.createElement('div'),label=document.createElement('label');
  const input=document.createElement('input'),status=document.createElement('p');
  input.type='file';input.accept='.json,application/json';
  label.textContent='Open a saved '+event.id+' pair review ';
  label.append(input);importer.append(label,status);
  importer.hidden=!valid || !pairs.size;
  let observed=null,request=0;
  input.onchange=async()=>{
    const file=input.files[0];
    const token=++request;
    if(!file)return;
    stop();
    try{
      const record=JSON.parse(await file.text());
      if(token!==request)return;
      const samples=record.samples;
      const pair=valid && pairs.get(samples?.[0]?.frame);
      if(!Object.entries(scope).every(([key,value])=>record[key]===value) ||
         !pair || !Array.isArray(samples) || samples.length!==2 ||
         !pair.every((r,i)=>samples[i]?.frame===r.frame && samples[i].camera===(i?3-event.camera:event.camera) &&
           samples[i].draw_ms===r.draw_ms && samples[i].clock_error_ms===r.clock_error_ms &&
           [...wrist[i].options].some(o=>o.value && o.value===samples[i].wrist_visibility)) ||
         record.separation_upper_ms!==separation(pair) ||
         ![...identity.options].some(o=>o.value && o.value===record.intended_dancer))throw Error();
      await seek(pair[0].frame);
      if(token!==request)return;
      if(observed!==pair)throw Error();
      identity.value=record.intended_dancer;
      wrist.forEach((field,i)=>{field.value=samples[i].wrist_visibility;});
      panel.open=true;
      status.textContent='Loaded the saved judgment for frames '+pair[0].frame+' and '+pair[1].frame+'.';
    }catch{
      if(token===request){
        form.reset();panel.open=false;
        status.textContent='Could not match this review to the cited images and timing.';
      }
    }finally{if(token===request)input.value='';}
  };
  form.onsubmit=e=>{
    e.preventDefault();
    if(!observed || !form.reportValidity())return;
    const record={...scope,
      reviewed_at:new Date().toISOString(),intended_dancer:identity.value,
      samples:observed.map((row,i)=>({camera:i?3-event.camera:event.camera,frame:row.frame,
        draw_ms:row.draw_ms,clock_error_ms:row.clock_error_ms,wrist_visibility:wrist[i].value})),
      separation_upper_ms:separation(observed)};
    const link=document.createElement('a');
    link.download='dancecoach-pair-review.json';
    link.href=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}));
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  function select(frame){
    status.textContent='';observed=null;form.reset();panel.open=false;panel.hidden=true;
    const pair=valid && frame && pairs.get(frame.frame);
    if(pair && pair[1].frame===frame.companion?.frame){
      observed=pair;panel.hidden=false;
    }
  }
  select(null);
  return {panel,select,importer};
}
