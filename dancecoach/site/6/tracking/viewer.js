const rows=await fetch('trials.json').then(r=>r.json());
const get=id=>document.getElementById(id);
const skill=get('skill'),frame=get('frame'),side=get('side'),play=get('play');
const body=document.querySelector('canvas').getContext('2d'),trace=get('trace').getContext('2d');
const chains=[[0,1,4,7,10],[0,2,5,8,11],[0,3,6,9,12,15],[9,16,18,20],[9,17,19,21]];
let start=null;
for(const name of Object.keys(rows))skill.add(new Option(name));
function draw(){
 const row=rows[skill.value],i=Number(frame.value);
 get('time').textContent=row.time_s[i].toFixed(2)+' s';
 body.clearRect(0,0,900,340);
 row.poses[i].forEach((p,k)=>{
  body.fillStyle='#48566c';body.font='18px sans-serif';body.fillText(['Generated','Commanded','Physical'][k],k*300+92,24);
  for(const chain of chains){
   body.beginPath();body.strokeStyle='#537ca6';body.lineWidth=4;
   chain.forEach((j,n)=>{const x=k*300+150+p[j][0]*133,y=327-p[j][1]*133;n?body.lineTo(x,y):body.moveTo(x,y);});body.stroke();
  }
 });
 trace.clearRect(0,0,900,150);
 function line(x,y,a,b,color){trace.strokeStyle=color;trace.beginPath();trace.moveTo(x,y);trace.lineTo(a,b);trace.stroke();}
 line(0,75,900,75,'gray');
 const n=side.selectedIndex,limit=Math.max(1,...row.errors_cm.flatMap(v=>v.map(e=>Math.abs(e[n]))));
 ['#4285bd','#df7832'].forEach((color,k)=>{trace.beginPath();trace.strokeStyle=color;row.errors_cm.forEach((v,j)=>{const x=900*j/(row.time_s.length-1),y=75-v[k][n]*65/limit;j?trace.lineTo(x,y):trace.moveTo(x,y);});trace.stroke();});
 const x=900*i/(row.time_s.length-1);line(x,0,x,150,'gray');
 trace.fillText('±'+limit.toFixed(1)+' cm',8,12);
}
function stop(){start=null;play.textContent='Play';}
function tick(now){if(start===null)return;frame.value=Math.floor((now-start)/20)%(Number(frame.max)+1);draw();requestAnimationFrame(tick);}
play.onclick=()=>{if(start!==null){stop();return;}start=performance.now()-20*Number(frame.value);play.textContent='Pause';requestAnimationFrame(tick);};
skill.onchange=()=>{stop();frame.max=rows[skill.value].time_s.length-1;frame.value=0;draw();};
frame.oninput=()=>{stop();draw();};side.onchange=draw;skill.onchange();
