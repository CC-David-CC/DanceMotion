"use strict";
const record=JSON.parse(document.getElementById("record").textContent);
const el=id=>document.getElementById(id);
const timing=record.timing;
const paired=timing?.samples.filter(s=>s.other_frame!==null);
let samples=paired?.length&&!record.annotating?paired:timing?.samples;
const panels=[];
const marks=record.cameras.map((_,i)=>!timing&&record.saved_cues?record.saved_cues[i].slice():[null,null,null]);
const positions=marks.map(row=>row[record.focus_cue]??0);
let generation=0, ready=false, current=0, playing=false, timer=null;
let aligning=false;
const alignButton=el("align");
if(alignButton && record.align_url && location.protocol==="http:")alignButton.hidden=false;
el("session").textContent=record.session_id+" · "+record.kind;
el("heading").textContent=timing?"Inspect aligned exposures":"Mark the three shared cues";
el("instruction").textContent=timing?"Step through the primary recording and inspect the second camera at each qualified time.":"In each view, find the same visible instant for each cue. Select its cue button to mark the displayed frame.";
el("timeline").hidden=!timing; el("export").hidden=!!timing;
if(!timing && record.saved_cues){
  el("reviewer").value=record.cue_reviewer;
  el("instruction").textContent=record.focus_cue===1?
    "The middle cues exceeded the timing tolerance. Both views are at the saved middle marks. Step to the same visible instant and update the affected cue.":
    "Both views are at their saved first cue. Step to the same visible instant in each view to update a mark.";
}
if(record.has_replay){
  const link=el("other-page");
  link.href=timing?"mark-cues.html":"index.html";
  link.textContent=timing?"Mark cues on the individual recordings":"Open the aligned replay";
  link.hidden=false;
}
if(timing){
  if(record.has_action_review){
    const link=el("annotation-link");
    link.href=record.annotating?"index.html":"annotate.html";
    link.textContent=record.annotating?"Return to replay":"Review and label movement intervals";
    link.hidden=false;
  }
  const summary=el("pair-summary");
  const checkError=Math.abs(timing.independent_check_error_s*1000).toFixed(1);
  summary.textContent=paired.length+" of "+timing.samples.length+" primary exposures have a timing match. "+
    "Middle cue discrepancy "+checkError+" ms (tolerance "+record.max_skew_ms+" ms).";
  summary.hidden=false;
}
function complete(){
  return marks.every(row=>row.every(Number.isInteger)&&row[0]<row[1]&&row[1]<row[2]);
}
function controls(){
  for(let c=0;c<panels.length;c++){
    const panel=panels[c], position=positions[c];
    panel.querySelector(".back").disabled=position<=0;
    panel.querySelector(".forward").disabled=position>=record.cameras[c].pts.length-1;
    panel.querySelectorAll(".cues button").forEach((button,i)=>{
      button.disabled=!ready;button.textContent=record.cue_labels[i]+(marks[c][i]===null?" · mark frame":" · frame "+marks[c][i]+" ✓");
    });
  }
  el("download").disabled=!complete()||!ready||!el("reviewer").value.trim();
  if(alignButton)alignButton.disabled=aligning||el("download").disabled;
  if(timing){el("prev").disabled=current===0;el("next").disabled=current===samples.length-1;}
}
for(const [c,camera] of record.cameras.entries()){
  const panel=el("camera").content.firstElementChild.cloneNode(true);
  panels.push(panel);el("views").append(panel);panel.querySelector("h2").textContent=camera.id;
  if(camera.view_note)panel.querySelector("h2").append(" · "+camera.view_note);
  panel.querySelector(".seek").hidden=!!timing;
  const slider=panel.querySelector("input");slider.max=camera.pts.length-1;slider.value=positions[c];
  function seek(i){positions[c]=Math.max(0,Math.min(camera.pts.length-1,i));slider.value=positions[c];draw();}
  slider.oninput=()=>seek(Number(slider.value));
  panel.querySelector(".back").onclick=()=>seek(positions[c]-1);
  panel.querySelector(".forward").onclick=()=>seek(positions[c]+1);
  record.cue_labels.forEach((_,i)=>{
    const button=document.createElement("button");panel.querySelector(".cues").append(button);
    button.onclick=()=>{if(!ready)return;marks[c][i]=positions[c];controls();
      el("status").textContent=marks.some(row=>row.every(Number.isInteger)&&!(row[0]<row[1]&&row[1]<row[2]))?
        "Mark the three cues in chronological order on each camera.":"";};
  });
}
function elapsed(camera,index){
  const [n,d]=camera.time_base.split("/").map(Number);
  return Number(BigInt(camera.pts[index])-BigInt(camera.pts[0]))*n/d;
}
async function draw(){
  const token=++generation;ready=false;controls();
  const sample=samples?.[current],indices=sample?[sample.primary_frame,sample.other_frame]:positions.slice();
  try{
    const images=await Promise.all(indices.map(async(index,c)=>{
      if(index===null)return null;
      const img=new Image();img.alt=record.cameras[c].id+" frame "+index;
      img.src=record.cameras[c].directory+"/"+String(index).padStart(6,"0")+".jpg";
      await img.decode();return img;
    }));
    if(token!==generation)return;
    images.forEach((img,c)=>{
      const panel=panels[c],fig=panel.querySelector("figure"),old=fig.querySelector("img"),msg=fig.querySelector("p"),info=panel.querySelector("output");
      if(img){
        old.replaceWith(img);msg.hidden=true;
        info.textContent="Frame "+indices[c]+" · "+elapsed(record.cameras[c],indices[c]).toFixed(3)+" s";
      }else{
        old.hidden=true;msg.hidden=false;
        msg.textContent=timing.independent_check_pass?"No exposure within the timing tolerance":"Independent timing cue failed";
        info.textContent="Nearest exposure differs by "+(1000*Math.abs(sample.nearest_skew_s)).toFixed(1)+" ms";
      }
    });
    if(sample){
      el("clock").textContent=sample.time_s.toFixed(3)+" s · "+(sample.other_frame===null?"single view":"paired");
      el("position").value=current;
    }
    ready=true;controls();
  }catch(e){if(token===generation){stop();el("status").textContent="Could not open the selected camera frame.";}}
}
function stop(){playing=false;clearTimeout(timer);el("play").textContent="Play";}
function go(i){stop();current=Math.max(0,Math.min(samples.length-1,i));draw();}
if(timing){
  el("mode").value=samples===paired?"paired":"all";el("mode").options[0].disabled=!paired.length;
  el("mode").onchange=()=>{
    const frame=samples[current].primary_frame;
    samples=el("mode").value==="all"?timing.samples:paired;
    el("position").max=samples.length-1;
    const next=samples.findIndex(s=>s.primary_frame>=frame);go(next===-1?samples.length-1:next);
  };
  el("position").max=samples.length-1;el("position").value=0;
  el("position").oninput=()=>go(Number(el("position").value));el("prev").onclick=()=>go(current-1);el("next").onclick=()=>go(current+1);
  el("play").onclick=()=>{
    if(playing){stop();return;}
    if(current===samples.length-1)current=0;
    playing=true;el("play").textContent="Pause";
    let start=performance.now(),base=samples[current].time_s;
    async function tick(){
      if(!playing)return;
      const now=base+(performance.now()-start)/1000;
      while(current+1<samples.length&&samples[current+1].time_s<=now)current++;
      const token=generation+1;
      await draw();if(!playing||generation!==token)return;
      if(current===samples.length-1){
        if(!el("loop").checked){stop();return;}
        current=0;base=samples[0].time_s;start=performance.now();timer=setTimeout(tick,20);
      }else{timer=setTimeout(tick,Math.max(0,(samples[current+1].time_s-base)*1000-(performance.now()-start)));}
    }
    tick();
  };
}
el("reviewer").oninput=controls;
function cueRecord(){
  return {format:"dancecoach-cue-marks-v1",session_id:record.session_id,cue_labels:record.cue_labels,
    reviewer:el("reviewer").value.trim(),cameras:record.cameras.map((c,i)=>({id:c.id,sha256:c.sha256,time_base:c.time_base,
      cue_frames:marks[i].slice(),cue_pts:marks[i].map(j=>c.pts[j])}))};
}
if(alignButton)alignButton.onclick=async()=>{
  aligning=true;controls();el("status").textContent="Checking cue timing and preparing the aligned replay…";
  try{
    const response=await fetch(record.align_url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(cueRecord())});
    const result=await response.json();
    if(!response.ok)throw Error(result.detail||"Could not align recordings.");
    location.assign(result.replay);
  }catch(error){el("status").textContent=error.message;aligning=false;controls();}
};
el("download").onclick=()=>{
  if(el("download").disabled)return;
  const link=document.createElement("a"),url=URL.createObjectURL(new Blob([JSON.stringify(cueRecord(),null,2)+"\n"],{type:"application/json"}));
  link.href=url;link.download="cue-marks.json";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
draw();
