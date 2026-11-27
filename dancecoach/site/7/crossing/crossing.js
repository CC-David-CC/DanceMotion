const video=document.querySelector('video'),mode=document.querySelector('#mode');
const scores=await fetch('scores.json').then(r=>r.json());
document.querySelector('#cross').onclick=()=>{video.pause();video.currentTime=scores.cross_tick/scores.source_fps;};
mode.onchange=()=>{
  const t=video.currentTime,playing=!video.paused;
  video.onloadedmetadata=()=>{video.currentTime=t;if(playing)video.play().catch(()=>{});};
  video.src=mode.value+'.mp4';
};
const tracks=await fetch('observed-tracks.json').then(r=>r.json());
const choose=document.querySelector('#target'),message=document.querySelector('#tracking');
const tick=()=>Math.min(100,Math.max(0,Math.floor(video.currentTime*50+1e-6)));
let selected=null,anchor=null;
function refresh(){
  const candidates=tracks[tick()]||[];
  if(!selected){
    const key=candidates.join(',');
    if(choose.dataset.options!==key){
      choose.replaceChildren(new Option('Choose a track',''));
      for(const id of candidates)choose.add(new Option('Track '+id,id));
      choose.dataset.options=key;
    }
    message.textContent=candidates.length?'Select an observed track, then scrub the replay.':'No confirmed stereo track at this instant.';
  }else{
    message.textContent='Selected track '+selected+' at '+(anchor/50).toFixed(2)+' s. '+
      (candidates.includes(selected)?'The observer reports that track at this instant.':'Identity is uncertain here. Choose another observation to identify the dancer.');
  }
}
const available=Object.keys(tracks).map(Number).filter(t=>tracks[t].length);
document.querySelector('#find').disabled=!available.length;
document.querySelector('#find').onclick=()=>{
  selected=null;choose.dataset.options='reset';video.pause();
  const next=available.find(t=>t>tick())??available[0];
  if(mode.value!=='estimated'){mode.value='estimated';video.onloadedmetadata=()=>{video.currentTime=next/50;};video.src='estimated.mp4';}
  else video.currentTime=next/50;
};
choose.onchange=()=>{selected=Number(choose.value)||null;anchor=tick();video.pause();refresh();};
for(const event of ['timeupdate','seeked','loadeddata'])video.addEventListener(event,refresh);
refresh();
