const panel=document.querySelector('#carry');
const replay=panel.querySelector('video');
const seek=panel.querySelector('button');
seek.addEventListener('click',()=>{
  replay.pause();
  replay.currentTime=(Number(seek.dataset.frame)+0.25)/50;
});
function ready(){seek.disabled=replay.readyState<1;}
replay.addEventListener('loadedmetadata',ready);
ready();
