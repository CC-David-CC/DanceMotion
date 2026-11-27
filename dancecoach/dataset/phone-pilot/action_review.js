"use strict";
const rubric=record.rubric, labels=[];
const firstFrame=timing.samples[0].primary_frame;
const cameraVisibility=[];
let startFrame=null, endFrame=null, unsaved=false;
function options(select, values){
  select.add(new Option("Choose…",""));
  for(const [key,name] of Object.entries(values))select.add(new Option(name,key));
}
for(const [id,field] of Object.entries({role:"reviewer_role",action:"action",extent:"extent",side:"side",confidence:"confidence"}))
  options(el(id),rubric[field]);
el("action").onchange=()=>{el("action-guidance").textContent=rubric.instructions[el("action").value]||"";};
options(el("subject"),Object.fromEntries(record.subjects.map(s=>[s,s])));
el("subject").add(new Option("Cannot identify dancer","__unidentified"));
for(const c of record.cameras){
  const label=document.createElement("label"),select=document.createElement("select");
  label.textContent=c.id+" · visibility of this movement";
  options(select,rubric.visibility);
  label.append(select);el("visibility").append(label);cameraVisibility.push(select);
}
function interval(start,end){
  if(!Number.isInteger(start)||!Number.isInteger(end)||start<firstFrame||end<start||
      end>timing.samples.at(-1).primary_frame)throw Error("Mark the first and last exposures in chronological order.");
  return timing.samples.slice(start-firstFrame,end-firstFrame+1);
}
function evidence(rows,c){
  const camera=record.cameras[c];
  const ids=rows.map(r=>c===0?r.primary_frame:r.other_frame).filter(id=>id!==null);
  const stamp=i=>({frame:i,pts:camera.pts[i]});
  return {camera:camera.id,sha256:camera.sha256,time_base:camera.time_base,matched_ticks:ids.length,
    distinct_frames:new Set(ids).size,first:ids.length?stamp(ids[0]):null,last:ids.length?stamp(ids.at(-1)):null};
}
function mark(first){
  if(!ready){el("label-status").textContent="Wait for the selected frame to load.";return;}
  stop();
  const frame=samples[current].primary_frame;
  if(first)startFrame=frame;else endFrame=frame;
  el("bounds").textContent="Frames "+(startFrame??"…")+" to "+(endFrame??"…");
  el("label-status").textContent="";
  if(startFrame!==null && endFrame!==null && endFrame>=startFrame){
    const rows=interval(startFrame,endFrame);
    cameraVisibility.forEach((select,i)=>{
      const present=i===0||rows.some(row=>row.other_frame!==null);
      for(const opt of select.options)if(opt.value)opt.disabled=present===(opt.value==="unavailable");
      if(!present)select.value="unavailable";else if(select.value==="unavailable")select.value="";
    });
  }
}
el("mark-first").onclick=()=>mark(true);
el("mark-last").onclick=()=>mark(false);
function checkLabel(entry,previous){
  const rows=interval(entry.start_frame,entry.end_frame);
  if(typeof entry.id!=="string" || !entry.id.trim() || previous.some(r=>r.id===entry.id))throw Error("Each interval needs its own ID.");
  if(typeof entry.authored_at_utc!=="string" || new Date(entry.authored_at_utc).toISOString()!==entry.authored_at_utc)
    throw Error("Missing reviewer-device timestamp.");
  if(entry.supersedes!==null && (!previous.some(r=>r.id===entry.supersedes)||previous.some(r=>r.supersedes===entry.supersedes)))
    throw Error("Choose a current interval to revise.");
  if(!record.subjects.includes(entry.subject)&&entry.subject!=="__unidentified")throw Error("Choose the dancer or mark the identity unclear.");
  for(const field of ["action","extent","side","confidence"])
    if(!Object.hasOwn(rubric[field],entry[field]))throw Error("Choose the action, extent, side and confidence.");
  if(typeof entry.observation!=="string"||!entry.observation.trim())throw Error("Add an observation or explain the uncertainty.");
  if(entry.start_s!==rows[0].time_s || entry.end_s!==rows.at(-1).time_s || entry.views.length!==record.cameras.length)
    throw Error("Interval timing differs from this session.");
  for(const [i,view] of entry.views.entries()){
    const {visibility,...actual}=view;
    const expected=evidence(rows,i);
    if(!Object.hasOwn(rubric.visibility,visibility)||(visibility==="unavailable")!==(expected.matched_ticks===0))
      throw Error("Choose visibility for each camera with a matched exposure.");
    for(const k of Object.keys(expected)){
      if(["first","last"].includes(k)){
        const a=actual[k],b=expected[k];
        if(a===null&&b===null)continue;
        if(!a||!b||a.frame!==b.frame||a.pts!==b.pts)throw Error("A view refers to different footage.");
      }else if(actual[k]!==expected[k])throw Error("A view refers to different footage.");
    }
  }
}
function jump(frame){
  el("mode").value="all";samples=timing.samples;el("position").max=samples.length-1;go(frame-firstFrame);
}
function listLabels(){
  const list=el("labels"),rev=el("supersedes");
  list.replaceChildren();rev.replaceChildren(new Option("New interval",""));
  const revised=new Set(labels.map(x=>x.supersedes));
  for(const x of labels){
    const text=rubric.action[x.action]+" · "+x.subject+" · "+x.start_s.toFixed(3)+"–"+x.end_s.toFixed(3)+" s";
    const li=document.createElement("li");
    li.textContent=text+" · "+rubric.extent[x.extent]+" · "+rubric.side[x.side]+" · "+rubric.confidence[x.confidence]+" · "+x.observation+(revised.has(x.id)?" (revised)":"")+" ";
    const views=document.createElement("p");
    views.textContent=x.views.map(v=>v.camera+" · "+rubric.visibility[v.visibility]+" ("+v.distinct_frames+" frames)").join(" / ");
    li.append(views);
    for(const [label,frame] of [["First",x.start_frame],["Last",x.end_frame]]){
      const btn=document.createElement("button");btn.textContent=label;btn.onclick=()=>jump(frame);li.append(btn);
    }
    list.append(li);
    if(!revised.has(x.id))rev.add(new Option(text,x.id));
  }
  el("save-labels").disabled=!labels.length;
  if(el("store-review"))el("store-review").disabled=!labels.length;
  el("annotator").disabled=el("role").disabled=!!labels.length;
}
function checkReviewer(name,role){
  if(typeof name!=="string" || !name.trim() || !Object.hasOwn(rubric.reviewer_role,role))throw Error("Enter a reviewer alias and role.");
}
el("add-label").onclick=()=>{
  try{
    checkReviewer(el("annotator").value,el("role").value);
    const rows=interval(startFrame,endFrame);
    const item={id:crypto.randomUUID(),authored_at_utc:new Date().toISOString(),supersedes:el("supersedes").value||null,start_frame:startFrame,end_frame:endFrame,
      start_s:rows[0].time_s,end_s:rows.at(-1).time_s,subject:el("subject").value,action:el("action").value,
      side:el("side").value,extent:el("extent").value,confidence:el("confidence").value,observation:el("observation").value.trim(),
      views:cameraVisibility.map((select,i)=>({...evidence(rows,i),visibility:select.value}))};
    checkLabel(item,labels);labels.push(item);unsaved=true;listLabels();
    startFrame=endFrame=null;el("bounds").textContent="";el("observation").value="";
    for(const id of ["subject","action","extent","side","confidence"])el(id).value="";
    el("action-guidance").textContent="";
    cameraVisibility.forEach(s=>{s.value="";for(const opt of s.options)opt.disabled=false;});
    el("label-status").textContent="Interval kept. Download the review to save it on this device.";
  }catch(error){el("label-status").textContent=error.message;}
};
function metadata(){return {format:"dancecoach-action-review-v1",rubric_version:rubric.version,rubric_sha256:record.rubric_sha256,
  session_id:record.session_id,session_sha256:record.session_sha256,kind:record.kind};}
function reviewRecord(){return {...metadata(),reviewer:el("annotator").value.trim(),reviewer_role:el("role").value,labels};}
if(record.save_review_url && location.protocol==="http:"){
  const button=el("store-review");
  button.hidden=false;
  button.onclick=async()=>{
    const data=JSON.stringify(reviewRecord());
    button.disabled=true;el("label-status").textContent="Checking the review against the original recordings…";
    try{
      const response=await fetch(record.save_review_url,{method:"POST",headers:{"Content-Type":"application/json"},body:data});
      const result=await response.json();
      if(!response.ok)throw Error(result.detail||"Could not save this review.");
      if(data===JSON.stringify(reviewRecord()))unsaved=false;
      el("label-status").textContent="Verified and saved "+result.current_intervals+" current interval(s) · "+result.sha256.slice(0,12);
    }catch(error){el("label-status").textContent=error.message;}
    finally{button.disabled=false;}
  };
}
el("save-labels").onclick=()=>{
  const data=reviewRecord();
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+"\n"],{type:"application/json"}));
  const link=document.createElement("a");link.href=url;link.download="movement-review.json";link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);unsaved=false;
};
el("load-labels").onchange=async e=>{
  try{
    if(labels.length)throw Error("Open a fresh worksheet before resuming another review.");
    const file=e.target.files[0];if(!file)return;
    const data=JSON.parse(await file.text());
    for(const [k,v] of Object.entries(metadata()))if(data[k]!==v)throw Error("This review belongs to a different session or rubric.");
    checkReviewer(data.reviewer,data.reviewer_role);
    if(!Array.isArray(data.labels)||!data.labels.length)throw Error("The review has no intervals.");
    const prior=[];for(const item of data.labels){checkLabel(item,prior);prior.push(item);}
    labels.push(...prior);el("annotator").value=data.reviewer;el("role").value=data.reviewer_role;listLabels();
    el("label-status").textContent="Review loaded.";
  }catch(error){el("label-status").textContent=error.message;}finally{e.target.value="";}
};
window.addEventListener("beforeunload",event=>{if(unsaved){event.preventDefault();event.returnValue="";}});
