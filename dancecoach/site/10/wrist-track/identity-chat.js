const form=document.querySelector('#identity-form');
const input=document.querySelector('#identity-question');
const player=document.querySelector('#open-arm-player');
const status=document.querySelector('#identity-status');
const key='dancecoach.open-arms.identity.v1';
let turns=[];
try { turns=JSON.parse(sessionStorage.getItem(key))||[]; } catch {}
function show(turn){
  const article=document.createElement('article');
  const q=document.createElement('strong'), a=document.createElement('p');
  q.textContent=turn.question;a.textContent=turn.answer;article.append(q,a);
  for(const event of turn.events){
    const button=document.createElement('button');
    button.textContent='Inspect both cameras at '+event.start_s.toFixed(1)+' s';
    button.onclick=()=>{
      player.pause();player.currentTime=event.start_s;
      player.scrollIntoView({block:'center'});
    };
    article.append(button);
  }
  document.querySelector('#identity-turns').append(article);
}
turns.forEach(show);
form.onsubmit=async e=>{
  e.preventDefault();
  const question=input.value.trim(), button=form.querySelector('button');
  if(!question || button.disabled)return;
  button.disabled=true;status.textContent='Checking the wrist observations…';
  try{
    const response=await fetch('../../wrist-identity-chat',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({question,
        history:turns.slice(-4).map(({question,answer})=>({question,answer}))})});
    if(!response.ok)throw Error();
    const turn={question,...await response.json()};
    turns.push(turn);show(turn);input.value='';status.textContent='';
    try{sessionStorage.setItem(key,JSON.stringify(turns));}catch{}
  }catch{status.textContent='The coach could not answer. Try again.';}
  finally{button.disabled=false;}
};
