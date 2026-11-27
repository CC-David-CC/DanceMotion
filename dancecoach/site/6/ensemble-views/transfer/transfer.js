const rig=document.querySelector('#rig'),model=document.querySelector('#model'),sample=document.querySelector('#sample');
const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d'),status=document.querySelector('#status');
const cache=new Map();
async function data(url){
  if(!cache.has(url))cache.set(url,fetch(url).then(r=>{if(!r.ok)throw Error(url);return r.json()}).catch(e=>{cache.delete(url);throw e}));
  return cache.get(url);
}
let version=0;
async function draw(){
  const token=++version,dir=rig.value;
  const records=await data(dir+'samples.json');
  if(token!==version)return;
  if(!sample.options.length)for(const r of records)sample.add(new Option(r.view+' · '+r.time.toFixed(2)+' s'));
  const r=records[sample.selectedIndex],image=new Image();
  image.src=dir+'physical-six/'+r.path;
  const [poses]=await Promise.all([data(dir+'physical-six/shared-'+model.value+'rgb-grid-pose-estimates.json'),image.decode()]);
  if(token!==version)return;
  ctx.drawImage(image,0,0);
  const found=poses[r.tick][r.view];
  for(const [i,side] of ['left','right'].entries()){
    ctx.strokeStyle=i?'cyan':'magenta';ctx.lineWidth=1.7;
    for(const pair of r.wrists){const [x,y]=pair[i];ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);ctx.stroke()}
    for(const pose of found){const point=pose[side+'_wrist'];if(!point)continue;const [x,y]=point;ctx.beginPath();ctx.moveTo(x-4,y);ctx.lineTo(x+4,y);ctx.moveTo(x,y-4);ctx.lineTo(x,y+4);ctx.stroke()}
  }
  status.textContent=found.length+' estimated poses · '+r.view+' · '+r.time.toFixed(2)+' s';
}
function update(){draw().catch(()=>{status.textContent='Camera comparison unavailable.'})}
rig.onchange=model.onchange=sample.onchange=update;
for(const row of await data('summary.json')){
  const tr=document.createElement('tr');
  for(const value of [row.rig,row.model,row.accurate,row.reconstructed,row.median_cm]){
    const td=document.createElement('td');
    if(value===row.model){const a=document.createElement('a');a.href=row.url;a.textContent=value;td.append(a)}else td.textContent=value;
    tr.append(td);
  }
  document.querySelector('tbody').append(tr);
}
for(const [rigName,cohort] of Object.entries(await data('paired-wrist-errors.json'))){
  for(const [method,score] of Object.entries(cohort.results)){
    const row=document.createElement('tr');
    for(const value of [rigName==='changed'?'Changed':'Earlier layout',
        {upstream:'Frozen observer',kinematic:'Kinematic training',actuated:'Actuated training'}[method],
        cohort.shared_wrist_times,score.median_cm.toFixed(1),score.median_arm_lengths.toFixed(2)]){
      const cell=document.createElement('td');cell.textContent=value;row.append(cell);
    }
    document.querySelector('#paired').append(row);
  }
}
update();
