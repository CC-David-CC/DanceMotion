
const clip=document.querySelector('video'), slider=document.querySelector('#frame');
function display(i){slider.value=i;const [l,r,o]=trial.loads_N[i];document.querySelector('#loads').textContent=trial.time_s[i].toFixed(2)+' s · Ground load in newtons · Left '+l+' · Right '+r+' · Other '+o}
document.querySelector('#mode').onchange=e=>clip.classList.toggle('gaussian', Boolean(e.target.selectedIndex));
document.querySelector('#play').onclick=()=>clip.paused?clip.play():clip.pause();
clip.onplay=()=>play.textContent='Pause';clip.onpause=()=>play.textContent='Play';
slider.oninput=()=>{clip.pause();clip.currentTime=(Number(slider.value)+0.1)/20;display(Number(slider.value))};
function decoded(_,m){display(Math.min(99,Math.round(m.mediaTime*20)));clip.requestVideoFrameCallback(decoded)}
clip.requestVideoFrameCallback(decoded);display(0);
