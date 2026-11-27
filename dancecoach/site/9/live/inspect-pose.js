import {projectedArmRise} from './projected-arm.js';

export function drawArmPoints(canvas,points){
  const ctx=canvas.getContext('2d');
  for(const [name,[x,y]] of Object.entries(points)){
    ctx.fillStyle=name.startsWith('left')?'#60e1cc':'#ffb867';
    ctx.beginPath();
    ctx.arc(x*canvas.width,y*canvas.height,name.endsWith('wrist')?6:4,0,Math.PI*2);
    ctx.fill();
  }
}

// Associate both shoulder centers in image pixels. Require one unique nearby
// candidate for each previous pose and distinct assignments for the pair.
export function matchShoulders(previous,current,size){
  function shoulder(points){
    const left=points.left_shoulder,right=points.right_shoulder;
    if(!left || !right)return null;
    const [w,h]=size;
    const distance=(a,b)=>Math.hypot((a[0]-b[0])*w,(a[1]-b[1])*h);
    // Foreshortening can collapse the projected shoulder width during an overhead raise.
    // Use the shorter upper arm as a second scale estimate when both elbows are visible.
    const armSpan=points.left_elbow && points.right_elbow ?
      Math.min(distance(left,points.left_elbow),distance(right,points.right_elbow)) : 0;
    const span=Math.max(distance(left,right),armSpan);
    if(span<4)return null;
    return {x:(left[0]+right[0])*w/2,y:(left[1]+right[1])*h/2,span};
  }
  const old=previous.map(shoulder),next=current.map(shoulder);
  if(old.length!==2 || next.length!==2 || [...old,...next].some(s=>!s))return null;
  const assignment=[];
  for(const p of old){
    const nearby=next.map((q,i)=>Math.hypot(p.x-q.x,p.y-q.y)<=Math.min(p.span,q.span)?i:-1).filter(i=>i>=0);
    if(nearby.length!==1)return null;
    assignment.push(nearby[0]);
  }
  return assignment[0]===assignment[1]?null:assignment;
}

export function poseInspector(block,slot,askPose,liveCanvas,onSelection){
  const inspect=document.createElement('button'), panel=document.createElement('section');
  inspect.hidden=true;
  const tracking=document.createElement('p');
  const review=document.createElement('button');
  review.hidden=true;
  block.append(inspect,panel,review,tracking);
  let track=null;
  function stopTrack(message){
    track=null;onSelection(null);tracking.textContent=message;
  }
  let sample,revision=0;
  let lastMatch,lost;
  const recent=[];
  function nextIndex(prev,next,index){
    if(!next || next.cameraSource!==prev.cameraSource || next.seq!==prev.seq+1 || next.sampleMs<=prev.sampleMs ||
       next.sampleMs-prev.sampleMs>1500 || !next.size.every((v,i)=>v===prev.size[i]))return null;
    return matchShoulders(prev.candidates,next.candidates,next.size)?.[index]??null;
  }
  inspect.onclick=()=>open(sample,0);
  review.onclick=()=>open(lastMatch.sample,lastMatch.index);
  async function open(selected,initialIndex){
    if(!selected)return;
    const token=++revision;
    const bitmap=await createImageBitmap(selected.blob);
    if(token!==revision || !block.isConnected){bitmap.close();return;}
    const source=document.createElement('canvas');
    source.width=bitmap.width;source.height=bitmap.height;
    source.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
    const view=source.cloneNode(),caption=document.createElement('p');
    const form=document.createElement('form'),field=document.createElement('input'),ask=document.createElement('button');
    const answers=document.createElement('div'),prompt=document.createElement('label');
    prompt.textContent='Question about the selected pose ';
    field.required=true;field.maxLength=500;prompt.append(field);
    ask.textContent='Ask';form.append(prompt,ask);
    const histories=selected.candidates.map(()=>[]);
    let index=0, pending=false;
    function showAnswers(){
      answers.replaceChildren();
      for(const turn of histories[index]){
        const text=document.createElement('p');
        text.textContent=turn.question+' — '+turn.answer+' (camera '+slot+', frame '+selected.seq+', pose '+(index+1)+')';
        answers.append(text);
      }
    }
    form.onsubmit=async event=>{
      event.preventDefault();
      const question=field.value.trim(),number=index+1,history=histories[index];
      if(pending || !question)return;
      pending=true;ask.disabled=true;field.value='';
      try{
        const reply=await askPose({frame:selected.seq,number,points:selected.candidates[index],size:selected.size,
          signature:selected.signatures[index],history:history.slice(-4),question});
        history.push({question,answer:reply.answer});
        if(index===number-1)showAnswers();
      }catch(error){if(index===number-1)answers.textContent=error.message;}
      finally{pending=false;ask.disabled=false;}
    };
    panel.replaceChildren();
    const follow=document.createElement('button'),actions=document.createElement('div');
    follow.textContent='Follow selected pose in live view';
    const resume=document.createElement('button');
    const previous=lost;
    resume.hidden=!previous || selected.seq<=previous.last.sample.seq;
    if(previous)resume.textContent='Confirm same dancer as frame '+previous.last.sample.seq+' and resume';
    function startFollowing(continuation){
      if(continuation && (!previous || lost!==previous))return;
      let currentIndex=index,prev=selected;
      for(const next of recent.filter(s=>s.seq>selected.seq)){
        currentIndex=nextIndex(prev,next.pose,currentIndex);
        if(currentIndex===null)break;
        prev=next.pose;
      }
      if(!sample || currentIndex===null || prev.seq!==sample.seq){
        tracking.textContent='Freeze a more recent two-person frame. The selection could not be followed to the current image.';return;
      }
      const origin=continuation?previous.origin:{frame:selected.seq,pose:index+1,resumptions:[]};
      if(continuation)origin.resumptions.push({last_matched:previous.last.sample.seq,
        loss_frame:previous.loss,confirmed_frame:selected.seq,confirmed_pose:index+1});
      track={sample,index:currentIndex,start:origin.frame,origin};
      lastMatch={sample,index:currentIndex};lost=null;resume.hidden=true;
      review.textContent='Inspect last matched pose · frame '+sample.seq;review.hidden=false;
      onSelection(origin);
      tracking.textContent=continuation?'Reviewer resumed the dancer from frame '+origin.frame+
        ' at frame '+selected.seq+' (pose '+(index+1)+').':'Following pose '+(index+1)+' from frame '+selected.seq+' by shoulder position.';
    }
    follow.onclick=()=>startFollowing(false);
    resume.onclick=()=>startFollowing(true);
    actions.append(follow,resume);
    const buttons=selected.candidates.map((points,i)=>{
      const button=document.createElement('button');
      button.textContent='Pose '+(i+1);
      button.onclick=()=>{
        stopTrack('');index=i;field.value='';showAnswers();
        view.getContext('2d').drawImage(source,0,0);
        drawArmPoints(view,points);
        buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
        caption.textContent='Camera '+slot+' · frame '+selected.seq+' · pose '+(i+1)+' · '+
          Object.keys(points).length+' visible arm landmarks. Teal marks the left arm and orange the right.';
        for(const side of ['left','right']){
          const rise=projectedArmRise(points,side,view.width,view.height);
          const label=side==='left'?'Left wrist':'Right wrist';
          caption.textContent+=rise===null?' '+label+' height unavailable.':
            ' '+label+' '+Math.abs(rise).toFixed(2)+' projected arm lengths '+(rise<0?'below':'above')+' its shoulder.';
        }
      };
      return button;
    });
    panel.append(...buttons,view,caption);
    if(!resume.hidden){
      const prior=document.createElement('figure'),priorView=document.createElement('canvas'),priorLabel=document.createElement('figcaption');
      priorLabel.textContent='Last matched pose before loss · camera '+slot+' · frame '+previous.last.sample.seq;
      prior.append(priorView,priorLabel);panel.append(prior);
      const before=await createImageBitmap(previous.last.sample.blob);
      if(token!==revision || !block.isConnected){before.close();return;}
      priorView.width=before.width;priorView.height=before.height;
      priorView.getContext('2d').drawImage(before,0,0);before.close();
      drawArmPoints(priorView,previous.last.sample.candidates[previous.last.index]);
    }
    panel.append(actions,form,answers);
    buttons[initialIndex].click();
  }
  return (seq,blob,pose,sampleMs,cameraSource=null)=>{
    sample=pose?.candidates?.length===2?{...pose,seq,blob,sampleMs,cameraSource}:null;
    recent.push({seq,pose:sample && {seq,sampleMs,cameraSource,size:sample.size,candidates:sample.candidates}});
    if(recent.length>24)recent.shift();
    if(track){
      const index=nextIndex(track.sample,sample,track.index);
      if(index!==null){
        track.index=index;track.sample=sample;
        lastMatch={sample,index:track.index};
        review.textContent='Inspect last matched pose · frame '+seq;review.hidden=false;
        drawArmPoints(liveCanvas,sample.candidates[track.index]);
        tracking.textContent='Camera '+slot+' · following from frame '+track.start+' · frame '+seq+
          ' · pose '+(track.index+1)+' by shoulder position.';
      }else{
        lost={origin:track.origin,last:lastMatch,loss:seq};
        const why=sample && track.sample.cameraSource!==sample.cameraSource?' The camera source changed.':'';
        stopTrack('Track lost at frame '+seq+'.'+why+' Freeze a new two-person frame to select the dancer again.');
      }
    }
    inspect.hidden=!sample;
    if(sample)inspect.textContent='Inspect both poses in frame '+seq;
    return track?{origin:track.origin,points:sample.candidates[track.index]}:null;
  };
}
