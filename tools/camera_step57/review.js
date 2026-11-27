'use strict';
const data=JSON.parse(document.getElementById('DATA').textContent);
const selector=document.getElementById('frame'); let reversed=false;
for(const frame of data.frames){const o=document.createElement('option');o.value=frame;o.textContent=frame;selector.append(o);}
function display(){
 const all=data.rows.filter(x=>x.frame===Number(selector.value));
 let rows=all.filter(x=>!document.getElementById('moving').checked||x.camera==='camera_mobile_001').sort((a,b)=>a.camera.localeCompare(b.camera));
 if(reversed)rows.reverse();
 const host=document.getElementById('views');host.replaceChildren();
 const ns='http://www.w3.org/2000/svg';
 for(const r of rows){
  const card=document.createElement('article'),title=document.createElement('strong');title.textContent=r.camera+(r.camera==='camera_mobile_001'?' · NEW VIEW':' · REUSED FIXED VIEW');card.append(title);
  const box=document.createElement('div');box.className='image';const im=document.createElement('img');im.src=r.path;im.alt=r.camera+' at '+r.time+' seconds';im.onerror=()=>{document.getElementById('error').textContent='Could not load '+r.path;};box.append(im);
  if(document.getElementById('overlay').checked){const svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox',`0 0 ${r.width} ${r.height}`);
   for(const p of r.people){for(const [a,b] of data.edges){const line=document.createElementNS(ns,'line');const v=p.joints[a].pixel_xy,w=p.joints[b].pixel_xy;for(const [k,z] of Object.entries({x1:v[0],y1:v[1],x2:w[0],y2:w[1],stroke:'#00e9ea','stroke-width':1.3}))line.setAttribute(k,z);svg.append(line);}
    for(const [name,v] of Object.entries(p.joints)){const pt=document.createElementNS(ns,'circle');for(const [k,z] of Object.entries({cx:v.pixel_xy[0],cy:v.pixel_xy[1],r:2,fill:'#ffcf39'}))pt.setAttribute(k,z);svg.append(pt);}
    const text=document.createElementNS(ns,'text');text.setAttribute('x',p.joints.pelvis.pixel_xy[0]+5);text.setAttribute('y',p.joints.pelvis.pixel_xy[1]-8);text.setAttribute('fill','white');text.setAttribute('font-size','13');text.textContent=p.id;svg.append(text);
   }box.append(svg);}
  card.append(box);const a=document.createElement('a');a.href=r.path;a.textContent='Open original PNG';card.append(a);host.append(card);
 }
 const moving=all.find(r=>r.camera==='camera_mobile_001');document.getElementById('status').textContent=`Frame ${moving.frame} · exact t=${moving.time} s · ${rows.length} displayed views · unchanged world target ${moving.world}`;
 document.getElementById('calibration').textContent=JSON.stringify({stream:moving.stream,frame:moving.frame,time_seconds:moving.time,calibration:moving.calibration},null,2);
}
selector.onchange=display;document.getElementById('overlay').onchange=display;document.getElementById('moving').onchange=display;document.getElementById('reverse').onclick=()=>{reversed=!reversed;display();};display();
