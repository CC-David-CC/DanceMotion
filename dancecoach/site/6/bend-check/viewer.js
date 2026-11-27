const find = selector => document.querySelector(selector);
const video = find('video'), canvas = find('canvas'), ctx = canvas.getContext('2d');
const slider = find('#frame'), build = find('#build'), play = find('#play'), status = find('#readout');
const [poses, scores] = await Promise.all(['points.json','../bend-stereo-agreement.json'].map(async url => {
  const response = await fetch(url);
  if (!response.ok) throw Error('Could not load measurements');
  return response.json();
}));
function draw() {
  if (video.readyState < 2 || video.seeking) return;
  const frame = Math.min(48, Math.floor(video.currentTime * 5 + 1e-5));
  const name = build.value, col = build.selectedIndex;
  let observed = 0;
  for (const [row, view] of ['front','oblique'].entries()) {
    ctx.drawImage(video,320*col,320*row,320,320,320*row,0,320,320);
    const points = poses[name][view][frame];
    if (!points) continue;
    observed++;
    for (const [group,pair] of points.entries()) {
      for (const [x,y] of pair) {
        ctx.beginPath(); ctx.arc(x+320*row,y,5,0,2*Math.PI);
        ctx.strokeStyle='black'; ctx.lineWidth=4; ctx.stroke();
        ctx.strokeStyle=group===0?'#ffcc59':'#80f6ff'; ctx.lineWidth=2; ctx.stroke();
      }
    }
  }
  const accepted = scores.find(r=>r.video==='bend-human-plain' && r.build===name).retained_frames.includes(frame);
  slider.value=frame;
  status.textContent=(frame/5).toFixed(1)+' s · '+(observed<2?'Missing detections in '+(2-observed)+' of 2 views':accepted?'Both views pass the agreement check':'Views disagree · depth withheld');
}
function tick() { draw(); if (!video.paused) requestAnimationFrame(tick); }
video.addEventListener('playing',()=>{play.textContent='Pause'; tick();});
video.addEventListener('pause',()=>{play.textContent='Play'; draw();});
video.addEventListener('seeked',draw);
video.addEventListener('loadeddata',draw);
play.onclick=()=>{if(video.paused)video.play();else video.pause();};
slider.oninput=()=>{video.pause();video.currentTime=(Number(slider.value)+.1)/5;};
build.onchange=draw;
draw();
