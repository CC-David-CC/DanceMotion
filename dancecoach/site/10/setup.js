const form=document.getElementById('setup');
form.elements.unit.onchange=()=>{
  const max=form.elements.unit.value==='arm_lengths'?2:200;
  for(const name of ['minimum','uncertainty','sample_error']){
    form.elements[name].max=max;
    form.elements[name].value='';
  }
};
form.onsubmit=e=>{
  e.preventDefault();
  const f=form.elements, phrase=f.phrase.value.trim(), basis=f.basis.value.trim();
  const uncertainty=f.uncertainty.value===''?null:f.uncertainty.valueAsNumber;
  const sample_error=f.sample_error.value===''?null:f.sample_error.valueAsNumber;
  if(!phrase || ((uncertainty!==null || sample_error!==null) && !basis)){
    form.querySelector('[role=status]').textContent='Enter the phrase and give a basis for any uncertainty bound.';
    return;
  }
  const criterion={phrase,camera_count:Number(f.camera_count.value),timing_cue:f.timing_cue.value.trim() || null,side:f.side.value,minimum:f.minimum.valueAsNumber,uncertainty,sample_error,basis,
    unit:f.unit.value,metric:'sampled wrist above shoulder, '+f.unit.selectedOptions[0].textContent.toLowerCase(),recorded_at:new Date().toISOString()};
  try {
    sessionStorage.setItem('dancecoach.rehearsal.setup',JSON.stringify(criterion));
    location.assign('../9/live/?rehearsal=1');
  } catch {form.querySelector('[role=status]').textContent='This tab could not retain the rehearsal setup.';}
};

const bridge=document.querySelector('#wrist-bridge video');
for(const button of document.querySelectorAll('#wrist-bridge [data-frame]')){
  button.onclick=()=>{
    bridge.pause();
    bridge.currentTime=(Number(button.dataset.frame)+0.5)/5;
  };
}

const discussion=document.getElementById('bridge-chat');
const questionBox=discussion.querySelector('textarea');
const storageKey='dancecoach.wrist-bridge.471.v1';
const turns=JSON.parse(sessionStorage.getItem(storageKey)||'[]');
function displayTurn(turn){
  const article=document.createElement('article');
  const question=document.createElement('strong'),answer=document.createElement('p');
  question.textContent=turn.question+' · viewed frame '+turn.frame;
  answer.textContent=turn.answer;
  article.append(question,answer);
  for(const event of turn.events){
    const button=document.createElement('button');
    button.textContent=event.frame===event.last_frame?'Inspect frame '+event.frame:'Inspect frames '+event.frame+'–'+event.last_frame;
    button.onclick=()=>{bridge.pause();bridge.currentTime=(event.frame+.5)/5;bridge.scrollIntoView({block:'center'});};
    article.append(button);
  }
  document.getElementById('bridge-history').append(article);
}
turns.forEach(displayTurn);
discussion.onsubmit=async e=>{
  e.preventDefault();
  const question=questionBox.value.trim(),button=discussion.querySelector('button');
  if(!question || button.disabled)return;
  const frame=Math.min(26,Math.floor(bridge.currentTime*5));
  const history=turns.slice(-4).map(t=>({question:'[Viewing frame '+t.frame+'] '+t.question,answer:t.answer}));
  const status=discussion.querySelector('[role=status]');
  button.disabled=true;status.textContent='Reading the wrist track…';
  try{
    const response=await fetch('../wrist-bridge-chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,frame,history})});
    if(!response.ok)throw Error();
    const turn={question,frame,...await response.json()};
    turns.push(turn);displayTurn(turn);sessionStorage.setItem(storageKey,JSON.stringify(turns));
    if(questionBox.value.trim()===question)discussion.reset();
    status.textContent='';
  }catch{status.textContent='The coach could not answer. Try again.';}
  finally{button.disabled=false;}
};
