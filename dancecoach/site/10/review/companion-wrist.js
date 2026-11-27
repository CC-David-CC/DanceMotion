const el=id=>document.getElementById(id);
const views=['front','oblique'];
let rows,images,selected,index,armChecks,mirrorChecks;
function draw(){
  const row=selected[index];
  const mirror=mirrorChecks.get(row.front.frame);
  for(const [v,name] of views.entries()){
    const r=row[name],ctx=el(name).getContext('2d');
    ctx.drawImage(images.get(r.image),0,0);
    const [x,y]=r.nearest_source_wrist_px;
    ctx.lineWidth=2;ctx.strokeStyle='#00ffff';ctx.beginPath();ctx.arc(x,y,6,0,2*Math.PI);ctx.stroke();
    if(r.wrist_px){
      const [u,w]=r.wrist_px;
      ctx.strokeStyle='#ffe235';ctx.beginPath();ctx.moveTo(u-7,w);ctx.lineTo(u+7,w);ctx.moveTo(u,w-7);ctx.lineTo(u,w+7);ctx.stroke();
    }
    if(el('show-mirror').checked && mirror[name].mirrored_px){
      const [mx,my]=mirror[name].mirrored_px;ctx.strokeStyle='#ff48d2';ctx.strokeRect(mx-5,my-5,10,10);
    }
    el(name+'-caption').textContent='Camera '+(v+1)+' · frame '+r.frame+' · '+r.status+
      (r.error_range_px?' · wrist error '+r.error_range_px.map(e=>e.toFixed(2)).join('–')+' px':'');
  }
  el('status').textContent='Pair '+(index+1)+' of '+selected.length+' · '+row.time_s.toFixed(2)+' s into retry · camera 2 sampled '+
    Math.abs(row.gap_ms).toFixed(0)+' ms '+(row.gap_ms>=0?'later':'earlier')+' (clock bound ±'+row.clock_bound_ms+' ms).';
  const range=(values,digits)=>values.map(n=>n.toFixed(digits)).join('–');
  el('stereo').textContent='Across plausible source-frame matches, combining exact simulated wrist pixels gives '+
    range(row.ideal_stereo_error_cm,1)+' cm of 3D error relative to the front-view instant. '+
    (row.model_stereo_error_cm?'Using the detected wrist pixels gives '+range(row.model_stereo_error_cm,1)+
      ' cm. Maximum reprojection disagreement: '+row.max_reprojection_px.toFixed(1)+' px.':'A detected wrist is missing from at least one view.');
  el('alignment').textContent=row.interpolated?'Interpolating camera 2’s wrist between frames '+row.interpolated.frames.join(' and ')+
    ' at the front camera’s sampling time gives '+range(row.interpolated.stereo_error_cm,1)+' cm of 3D error.':'';
  const best=mirror.best;
  el('mirror-reading').textContent=el('show-mirror').checked?(best?
    'Closest ray agreement uses '+best.sources.join(' / ')+' estimates in camera order. Its 3D wrist error is '+
    range(best.error_cm,1)+' cm.':'No native or mirror-based pair met the 5 px reprojection check.'):'';
  const check=armChecks.get(row.front.frame);
  el('proportions').textContent=check?.lengths_m?
    'The larger of the two arm-segment length differences from the original estimate was '+
    (check.max_fractional_deviation*100).toFixed(1)+'%. '+
    (check.same_images_as_original?'Both camera images exactly repeat the original pose. ':'')+
    (check.length_pass?'This pair passes the 20% length check.':'This pair falls outside the 20% length limit.'):'';
  el('prev').disabled=index===0;el('next').disabled=index===selected.length-1;
}
function filter(){
  selected=el('filter').value==='all'?rows:rows.filter(r=>r.front.status!=='measurable' && r.oblique.status==='measurable');
  index=0;draw();
}
try{
  const get=async path=>{const res=await fetch(path);if(!res.ok)throw Error(res.status);return res.json();};
  const [report,fixture,lengths,mirror]=await Promise.all([get('retry-camera-wrists.json'),get('simulated-identity-review.json'),get('retry-arm-lengths.json'),get('retry-mirror.json')]);
  mirrorChecks=new Map(mirror.rows.map(r=>[r.frame,r]));
  el('show-mirror').onchange=()=>{if(images)draw();};
  armChecks=new Map(lengths.retry.map(r=>[r.frame,r]));
  rows=report.rows;
  const unique=new Map(rows.flatMap(row=>views.map(v=>[row[v].image,row[v].jpeg_sha256])));
  images=new Map(await Promise.all([...unique].map(async ([key,hash])=>{
    const url=fixture[2].replay_media.images[key];
    const bytes=Uint8Array.from(atob(url.split(',')[1]),c=>c.charCodeAt(0));
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
    if(digest!==hash)throw Error('Mismatched camera image');
    return [key,await createImageBitmap(new Blob([bytes],{type:'image/jpeg'}))];
  })));
  filter();el('filter').onchange=filter;
  const match=/^#front-(\d+)$/.exec(location.hash);
  if(match && rows.some(r=>r.front.frame===Number(match[1]))){
    el('filter').value='all';filter();index=rows.findIndex(r=>r.front.frame===Number(match[1]));draw();
  }
  el('next').onclick=()=>{index++;draw();};el('prev').onclick=()=>{index--;draw();};
}catch{el('status').textContent='The camera images and wrist measurements could not be loaded and verified.';}
