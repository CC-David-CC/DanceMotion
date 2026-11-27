const el=id=>document.getElementById(id);
const ctx=document.querySelector('canvas').getContext('2d');
try{
  const response=await fetch('samples.json');
  if(!response.ok)throw Error('samples');
  const {box,samples}=await response.json();
  const images=await Promise.all(samples.map(async s=>{
    const im=new Image();im.src=s.tick+'.jpg';await im.decode();return im;
  }));
  function draw(){
    const index=Number(el('tick').value)-samples[0].tick,s=samples[index];
    ctx.drawImage(images[index],0,0);
    ctx.lineWidth=2;ctx.strokeStyle='#ffdc44';ctx.strokeRect(...box);
    if(el('truth').checked)s.reference.forEach((person,i)=>{
      ctx.strokeStyle=i?'#ff85cf':'white';
      for(const [x,y] of person){ctx.beginPath();ctx.arc(x,y,6,0,2*Math.PI);ctx.stroke();}
    });
    ctx.strokeStyle='#00e6ed';
    for(const [x,y] of s.pose){
      ctx.beginPath();ctx.moveTo(x-4,y);ctx.lineTo(x+4,y);ctx.moveTo(x,y-4);ctx.lineTo(x,y+4);ctx.stroke();
    }
    el('number').textContent=s.tick;
    el('previous').disabled=index===0;
    el('next').disabled=index===samples.length-1;
    el('finding').textContent='At '+s.time_s.toFixed(2)+' s, '+(s.matched===null?'the torso could not be assigned to either dancer.':'the estimated torso matched dancer '+(s.matched+1)+'.');
    el('check').textContent=s.flow?s.flow.within_3px+' of 4 original torso landmarks tracked within 3 pixels of the new estimate. '+(s.flow.supported?'The motion check supported continuity.':'The motion check withheld identity.'):'The reference assignment on this frame establishes which dancer the box originally contained.';
  }
  el('tick').disabled=false;el('tick').oninput=draw;el('truth').onchange=draw;
  el('previous').onclick=()=>{el('tick').stepDown();draw();};
  el('next').onclick=()=>{el('tick').stepUp();draw();};
  const key='dancecoach.held-box.travel.v1';
  const turns=JSON.parse(sessionStorage.getItem(key)||'[]');
  const dancer=el('dancer');
  dancer.value=sessionStorage.getItem(key+'.dancer')||'';
  dancer.onchange=()=>sessionStorage.setItem(key+'.dancer',dancer.value);
  function display(turn){
    const article=document.createElement('article'),question=document.createElement('strong'),answer=document.createElement('p');
    question.textContent=(turn.dancer?'Dancer '+turn.dancer+' · ':'')+turn.question;answer.textContent=turn.answer;article.append(question,answer);
    function frameButton(frame,label){
      const button=document.createElement('button');
      button.textContent=label;
      button.onclick=()=>{
        el('tick').value=frame;draw();
        document.querySelector('canvas').scrollIntoView({block:'center'});
      };
      article.append(button);
    }
    if(Number.isInteger(turn.viewedFrame)){
      frameButton(turn.viewedFrame,'Viewed when asked · frame '+turn.viewedFrame);
    }
    for(const event of turn.events){
      frameButton(event.frame,'Inspect frame '+event.frame+' · '+event.start_s.toFixed(2)+' s');
    }
    el('history').append(article);
  }
  turns.forEach(display);
  const form=document.querySelector('form'),submit=form.querySelector('button');
  submit.disabled=false;
  form.onsubmit=async e=>{
    e.preventDefault();
    const question=el('question').value.trim();
    if(!question||submit.disabled)return;
    const viewedFrame=Number(el('tick').value);
    const selectedDancer=Number(dancer.value)||null;
    const history=turns.slice(-4).map(turn=>({
      question:(Number.isInteger(turn.viewedFrame)?'[Visitor was viewing frame '+turn.viewedFrame+'] ':'')+(turn.dancer?'[Discussing dancer '+turn.dancer+'] ':'')+turn.question,
      answer:turn.answer
    }));
    submit.disabled=true;el('status').textContent='Checking the camera frames…';
    try{
      const response=await fetch('../../held-box-chat',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({question,frame:viewedFrame,dancer:selectedDancer,history})});
      if(!response.ok)throw Error('chat');
      const turn={question,viewedFrame,dancer:selectedDancer,...await response.json()};
      display(turn);turns.push(turn);sessionStorage.setItem(key,JSON.stringify(turns));form.reset();el('status').textContent='';
    }catch{el('status').textContent='The coach could not answer. Try again.';}
    finally{submit.disabled=false;}
  };
  draw();
}catch{el('finding').textContent='The camera frames could not be loaded. Reload to retry.';}
