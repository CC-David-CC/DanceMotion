const get=id=>document.getElementById(id);
async function load(file){
  const r=await fetch(file);
  if(!r.ok)throw Error('Capture data unavailable');
  return r.json();
}
const [frames,fitted]=await Promise.all(['frames.json','fitted-wrists.json'].map(load)).catch(()=>[]);
if(!frames || fitted?.length!==frames.length || fitted.some((f,i)=>f.tick!==frames[i].tick)){
  get('decision').textContent='Capture data could not be loaded. Reload to retry.';
}else{
  const slider=get('tick'),advance=get('advance');
  let later=false;
  function describe(value){
    return Number.isFinite(value)?Math.abs(value).toFixed(3)+' projected arm lengths '+(value<0?'below':'above')+' shoulder':'measurement unavailable';
  }
  function estimates(){return get('skin').value==='fitted'?fitted:frames;}
  function render(){
    const f=frames[Number(slider.value)],estimate=estimates()[f.tick];
    get('capture').textContent='Sample '+f.tick+' · captured '+f.capture_s.toFixed(2)+' s · reviewing at '+(f.capture_s+(later ? 0.4 : 0)).toFixed(2)+' s';
    const prefix=get('skin').value==='fitted'?'fitted-':'';
    get('front').src=prefix+'front-'+f.tick+'.webp';
    get('first').textContent='Initial camera 1 estimate · '+describe(estimate.single);
    advance.textContent=later?'Return to capture time':'Advance 0.40 s';
    const slot=get('second');
    if(later && !f.dropped){
      const image=new Image();image.alt='Same dancer and capture time from camera 2';image.src=prefix+'orbit-'+f.tick+'.webp';slot.replaceChildren(image);
    }else slot.textContent=later?'Frame dropped':'Awaiting matching frame';
    get('decision').textContent=!later?'Showing the estimate available at capture.':f.dropped?
      'Camera 2 dropped this frame. The camera 1 estimate stands.':estimate.pair_measurable?
      'Revised two-camera estimate · '+describe(estimate.paired):'Matching image received. Arm landmarks were insufficient for a paired estimate.';
    get('reference').querySelector('p').textContent='Projected reference · '+describe(f.reference);
  }
  function select(i){slider.value=i;later=false;get('reference').open=false;render();}
  get('skin').onchange=render;
  slider.max=frames.length-1;
  slider.oninput=()=>select(slider.value);
  get('change').onclick=()=>select(estimates().findIndex(f=>f.pair_measurable && f.single<0 && f.paired>0));
  get('drop').onclick=()=>select(frames.findIndex(f=>f.dropped));
  advance.onclick=()=>{later=!later;render();};
  for(const id of ['tick','advance','change','drop'])get(id).disabled=false;
  const form=get('chat'),ask=form.querySelector('button'),field=form.querySelector('textarea');
  const history=new Map();
  ask.disabled=false;
  form.onsubmit=async e=>{
    e.preventDefault();
    const question=field.value.trim();
    if(!question || ask.disabled)return;
    const tick=Number(slider.value),rendering=get('skin').value,after_delivery=later;
    const scope=[tick,rendering,after_delivery].join('/');
    const turns=history.get(scope)??[];
    ask.disabled=true;get('chat-status').textContent='Reading the selected capture…';
    try{
      const response=await fetch('../../../../delayed-wrist-chat',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({question,tick,rendering,after_delivery,history:turns})});
      if(!response.ok)throw Error();
      const reply=await response.json();
      const article=document.createElement('article'),title=document.createElement('strong'),answer=document.createElement('p');
      title.textContent=question+' · sample '+tick+' · '+rendering+' feet';
      answer.textContent=reply.answer;
      article.append(title,answer);
      for(const event of reply.events){
        const button=document.createElement('button');
        button.textContent='Inspect '+event.id+' at '+event.available_s.toFixed(2)+' s';
        button.onclick=()=>{
          get('skin').value=rendering;select(tick);later=event.id==='delivery';render();
          get('capture').scrollIntoView({block:'center'});
        };
        article.append(button);
      }
      get('answers').prepend(article);history.set(scope,[...turns,{question,answer:reply.answer}].slice(-4));
      field.value='';get('chat-status').textContent='';
    }catch{get('chat-status').textContent='The coach could not answer. Try again.';}
    finally{ask.disabled=false;}
  };
  select(27);
}
