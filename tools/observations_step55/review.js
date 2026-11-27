/* A diagnostic view over references, not a neural fusion or tracking system. */
(function(root){
'use strict';
function select(data, session, world, cameras, reverse=false){
  const allowed=new Set(cameras);
  let rows=Object.values(data.observations).filter(o=>o.session_id===session &&
    data.views[o.view_id].world_sample_id===world && allowed.has(data.views[o.view_id].camera_label));
  rows.sort((a,b)=>data.views[a.view_id].camera_label.localeCompare(data.views[b.view_id].camera_label));
  if(reverse) rows.reverse();
  return rows;
}
function key(ids){return ids.slice().sort().join('|');}
function group(data, rows){
  if(!rows.length)return null;
  return data.groups.find(g=>key(g.observation_ids)===key(rows.map(r=>r.id))) || null;
}
function inputPreview(row){
  return {observation_token:row.id,stream_token:row.stream_id,timestamp_s:row.timestamp_s,
    width:row.width,height:row.height,png_bytes:'[original PNG bytes; omitted from this text preview]'};
}
function init(doc){
  const data=JSON.parse(doc.getElementById('review-data').textContent);
  const byId=id=>doc.getElementById(id),session=byId('session'),sample=byId('sample');
  const cameras=[...new Set(Object.values(data.views).map(v=>v.camera_label))].sort();
  let reversed=false;
  for(const [id,s] of Object.entries(data.sessions).sort((a,b)=>a[1].label.localeCompare(b[1].label))){
    const opt=doc.createElement('option');opt.value=id;opt.textContent=s.label;session.appendChild(opt);
  }
  for(const [id,s] of Object.entries(data.world_samples).sort((a,b)=>a[1].timestamp_s-b[1].timestamp_s)){
    const opt=doc.createElement('option');opt.value=id;opt.textContent=`Frame ${s.source_frame} · t=${s.timestamp_s.toPrecision(17)} s`;sample.appendChild(opt);
  }
  cameras.forEach(name=>{const label=doc.createElement('label'),input=doc.createElement('input');input.type='checkbox';input.checked=true;input.value=name;input.addEventListener('change',draw);label.append(input,doc.createTextNode(name));byId('cameras').appendChild(label);});
  function selected(){return [...byId('cameras').querySelectorAll('input')].filter(x=>x.checked).map(x=>x.value);}
  function elementNS(tag,attrs){const el=doc.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));return el;}
  function draw(){
    const rows=select(data,session.value,sample.value,selected(),reversed),g=group(data,rows),show=byId('overlay').checked;
    byId('cards').replaceChildren();byId('error').textContent='';
    byId('status').textContent=rows.length?`${rows.length} actual observation${rows.length===1?'':'s'} selected · ${g?'registered synchronized subset':'UNREGISTERED SUBSET'}`:'No current observations selected. No padded image or predicted state is generated.';
    byId('truth').hidden=!show;
    byId('truth').textContent=`Supervisor only: world target ${sample.value}. Selecting fewer cameras does not change this target. Group ${g?g.id:'none'}.`;
    byId('inputs').textContent=JSON.stringify(rows.map(inputPreview),null,2);
    if(!rows.length){const empty=doc.createElement('div');empty.className='empty';empty.textContent='Empty observation set. This page does not run a model.';byId('cards').appendChild(empty);return;}
    for(const row of rows){
      const v=data.views[row.view_id],card=doc.createElement('article');card.className='card';
      const title=doc.createElement('h3');title.textContent=v.camera_label+' · '+row.width+' × '+row.height+' · t='+row.timestamp_s+' s';card.appendChild(title);
      const pic=doc.createElement('div');pic.className='picture';const image=doc.createElement('img');image.src=row.image_url;image.alt=`Original ${v.camera_label} capture at ${row.timestamp_s} seconds`;image.addEventListener('error',()=>{byId('error').textContent='An original image could not load. Keep the page under the project renders directory; do not regenerate captures.';});pic.appendChild(image);
      if(show){
        const svg=elementNS('svg',{viewBox:`0 0 ${row.width} ${row.height}`,'aria-hidden':'true'});
        for(const person of v.people){
          for(const edge of v.skeleton_edges){const a=person.joints[edge[0]],b=person.joints[edge[1]];if(a&&b)svg.appendChild(elementNS('line',{x1:a.xy[0],y1:a.xy[1],x2:b.xy[0],y2:b.xy[1],stroke:'#6ae5e5','stroke-width':1.3}));}
          for(const joint of Object.values(person.joints))svg.appendChild(elementNS('circle',{cx:joint.xy[0],cy:joint.xy[1],r:2,fill:joint.classification==='other_dancer'?'#ff8a76':'#ffda69'}));
          const p=person.joints.pelvis||Object.values(person.joints)[0];const text=elementNS('text',{x:p.xy[0]+6,y:p.xy[1]-4});text.textContent=person.id;svg.appendChild(text);
        }
        pic.appendChild(svg);
      }
      card.appendChild(pic);const a=doc.createElement('a');a.href=row.image_url;a.textContent='Open unchanged source PNG';card.appendChild(a);
      if(show){const p=doc.createElement('p');p.className='muted';p.textContent='Geometric first-surface counts: '+JSON.stringify(v.counts)+'. Not anatomical visibility.';card.appendChild(p);}
      byId('cards').appendChild(card);
    }
  }
  ['session','sample','overlay'].forEach(id=>byId(id).addEventListener('change',draw));
  byId('one').addEventListener('click',()=>{[...byId('cameras').querySelectorAll('input')].forEach((x,i)=>x.checked=i===0);draw();});
  byId('all').addEventListener('click',()=>{byId('cameras').querySelectorAll('input').forEach(x=>x.checked=true);draw();});
  byId('none').addEventListener('click',()=>{byId('cameras').querySelectorAll('input').forEach(x=>x.checked=false);draw();});
  byId('reverse').addEventListener('click',()=>{reversed=!reversed;draw();});draw();
}
const api={select,group,inputPreview,key,init};
if(typeof module!=='undefined'&&module.exports)module.exports=api;
if(root.document)init(root.document);
})(typeof globalThis!=='undefined'?globalThis:this);
