const form=document.querySelector('#duet-chat');
const video=document.querySelector('#duet video');
const status=document.querySelector('#duet-status');
const key='dancecoach.duet-2107.timing.v1';
const history=JSON.parse(sessionStorage.getItem(key)||'[]');
const reviewForm=document.querySelector('#duet-review form');
const reviews=JSON.parse(sessionStorage.getItem(key+'.reviews')||'[]');
const sameFrame=(a,b)=>a.subject===b.subject && a.camera===b.camera && a.tick===b.tick;
function describeReview(r){
  document.querySelector('#duet-review-status').textContent='Review '+r.revision+' · '+r.subject+' · '+r.camera+' · '+(r.tick/10).toFixed(1)+' s · '+r.reading+(r.supersedes?' (revises review '+r.supersedes+')':'');
}
if(reviews.length)describeReview(reviews.at(-1));
reviewForm.onsubmit=e=>{
  e.preventDefault();
  if(video.readyState<2 || video.seeking){
    document.querySelector('#duet-review-status').textContent='Wait for the replay frame to load.';
    return;
  }
  video.pause();
  const r={...Object.fromEntries(new FormData(reviewForm)),tick:Math.min(26,Math.floor(video.currentTime*10+1e-6)),revision:reviews.length+1};
  r.supersedes=reviews.findLast(old=>sameFrame(old,r))?.revision || null;
  reviews.push(r);sessionStorage.setItem(key+'.reviews',JSON.stringify(reviews));describeReview(r);
};
function activeReviews(){
  const active=new Map();
  for(const r of reviews)active.set([r.camera,r.subject,r.tick].join('/'),r);
  return [...active.values()];
}
function show(turn){
  const article=document.createElement('article');
  for(const text of [turn.question,turn.answer]){
    const p=document.createElement('p');
    p.textContent=text;article.append(p);
  }
  for(const event of turn.events){
    const button=document.createElement('button');
    button.textContent=(event.id.startsWith('review-')?'Visitor review · ':event.id.startsWith('sample-')?'Model estimate · ':'')+event.camera+' · '+event.subject+' · '+event.time_s.toFixed(1)+' s';
    button.onclick=()=>{video.pause();video.currentTime=event.time_s;video.scrollIntoView({block:'center'});};
    article.append(button);
  }
  document.querySelector('#duet-answers').append(article);
}
history.forEach(show);
form.onsubmit=async e=>{
  e.preventDefault();
  const button=form.querySelector('button'),question=form.elements.question.value.trim();
  if(!question || button.disabled)return;
  button.disabled=true;status.textContent='Checking the camera observations…';
  try{
    const res=await fetch('../../duet-chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question,reviews:activeReviews(),history:history.slice(-4).map(({question,answer})=>({question,answer}))})});
    if(!res.ok)throw Error('The coach could not answer. Try again.');
    const turn={...await res.json(),question};
    history.push(turn);sessionStorage.setItem(key,JSON.stringify(history));
    show(turn);form.reset();status.textContent='';
  }catch(error){status.textContent=error.message;}
  finally{button.disabled=false;}
};
