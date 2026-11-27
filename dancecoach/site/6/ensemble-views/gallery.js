const select=document.querySelector('#scene'),slider=document.querySelector('#sample');
const status=document.querySelector('#status'),views=document.querySelector('#views');
const names={front:'Front',side:'Side',diagonal:'Diagonal',low:'Low camera',orbit:'Orbiting camera'};
const joint=document.querySelector('#joint'), cache=new Map();
let version=0, displayedScene;
const resolution=document.querySelector('#resolution');
const costume=document.querySelector('#shared');
const poseToggle=document.querySelector('#poses');
function readData(id){
  if(!cache.has(id)){
    cache.set(id,fetch(id).then(r=>{
      if(!r.ok)throw Error();
      return r.json();
    }).catch(error=>{cache.delete(id);throw error;}));
  }
  return cache.get(id);
}
try{
  const reply=await fetch('index.json');
  if(!reply.ok)throw Error();
  const {scenes}=await reply.json();
  for(const family of ['a','b'])for(const count of [1,3,10]){
    const id='ensemble_'+family+'-'+count;
    const label=(family==='a'?'Arm sweeps':'Small steps')+' · '+count+(count===1?' dancer':' dancers');
    select.add(new Option(label,id));
  }
  const query=new URLSearchParams(location.search);
  select.value=Object.hasOwn(scenes,query.get('scene'))?query.get('scene'):'ensemble_a-10';
  const initialIndex=scenes[select.value].findIndex(s=>String(s.tick)===query.get('tick'));
  if(initialIndex>=0)slider.value=initialIndex;
  poseToggle.value=['1','crops','grid','rgbgrid','ridge','swap'].includes(query.get('poses'))?query.get('poses'):'';
  resolution.value=query.get('width')==='640'?'640':'320';
  costume.checked=query.get('costume')==='shared';
  let initialJoint=query.get('joint')||'';
  async function display(){
    const token=++version;
    const id=select.value,{tick,time_s}=scenes[id][Number(slider.value)];
    resolution.disabled=!id.endsWith('-10');
    if(resolution.disabled)resolution.value='320';
    const large=resolution.value==='640';
    costume.disabled=!large;
    if(!large)costume.checked=false;
    const shared=costume.checked;
    for(const option of poseToggle.options){
      option.disabled=(option.hasAttribute('data-grid') && !large) ||
        (option.hasAttribute('data-shared') && !shared) ||
        (shared && option.value!=='' && option.value!=='rgbgrid' && !option.hasAttribute('data-shared'));
    }
    if(shared && poseToggle.selectedOptions[0]?.disabled)poseToggle.value='rgbgrid';
    if(!shared && poseToggle.selectedOptions[0]?.hasAttribute('data-shared'))poseToggle.value=large?'rgbgrid':'crops';
    if(!large && poseToggle.selectedOptions[0]?.hasAttribute('data-grid'))poseToggle.value='crops';
    const methodPrefix={crops:'cropped-',grid:'gray-grid-',rgbgrid:'rgb-grid-',ridge:'ridge-rgb-grid-',swap:'swap-rgb-grid-'}[poseToggle.value] || '';
    try{
      const [groups,estimates]=await Promise.all([readData(id+'/blocked-joints.json'),
        poseToggle.value?readData(id+'/'+(shared?'shared-':large?'640-':'')+methodPrefix+'pose-estimates.json'):null]);
      if(token!==version)return;
      const options=groups[tick];
      const previous=initialJoint || (id===displayedScene?joint.value:'');
      initialJoint='';
      joint.replaceChildren(new Option(options.length?'Choose a dancer and joint':'No cross-person obstruction',''));
      for(const item of options)joint.add(new Option(item.dancer+' · '+item.joint.replaceAll('_',' '),item.dancer+'/'+item.joint));
      const selected=options.find(x=>x.dancer+'/'+x.joint===previous);
      joint.value=selected?previous:'';
      joint.disabled=!options.length;
      displayedScene=id;
      const figures=await Promise.all(Object.entries(names).map(async([key,name])=>{
        const img=new Image();img.src=id+'/'+(shared?'shared/':large?'640/':'')+key+'/'+String(tick).padStart(4,'0')+'.png';
        if(poseToggle.value==='grid')img.style.filter='grayscale(1)';
        img.alt=name+' at '+time_s.toFixed(2)+' seconds';await img.decode();
        const fig=document.createElement('figure'),caption=document.createElement('figcaption');
        const panel=document.createElement('div');panel.className='panel';panel.append(img);
        caption.textContent=name;
        if(estimates){
          const poses=estimates[tick][key];
          caption.textContent+=' · '+poses.length+' estimated '+(poses.length===1?'pose':'poses');
          const layer=document.createElement('canvas');layer.width=img.naturalWidth;layer.height=img.naturalHeight;
          const ctx=layer.getContext('2d');
          for(const points of poses){
            for(const [x,y] of Object.values(points)){
              ctx.beginPath();ctx.arc(x,y,large?4:2,0,2*Math.PI);ctx.fillStyle='#fff';ctx.fill();ctx.strokeStyle='#191919';ctx.stroke();
            }
          }
          panel.append(layer);
        }
        if(selected){
          const [x,y,owner]=selected.views[key];
          const marker=document.createElement('span');marker.className='marker';
          marker.style.left=x/320*100+'%';marker.style.top=y/240*100+'%';
          panel.append(marker);
          caption.textContent+=' · first surface: '+owner+(owner===selected.dancer?' (selected dancer)':'');
        }
        fig.append(panel,caption);return fig;
      }));
      if(token!==version)return;
      views.replaceChildren(...figures);
      const params=new URLSearchParams({scene:id,tick});
      if(shared)params.set('costume','shared');
      if(large)params.set('width','640');
      if(estimates)params.set('poses',poseToggle.value);
      if(selected)params.set('joint',joint.value);
      history.replaceState(null,'','?'+params);
      status.textContent=time_s.toFixed(2)+' s · source frame '+tick+' (20 Hz, first frame 0)';
    }catch{if(token===version)status.textContent='Camera images could not be loaded.';}
  }
  select.onchange=slider.oninput=joint.onchange=poseToggle.onchange=resolution.onchange=costume.onchange=display;await display();
}catch{status.textContent='Capture index could not be loaded.';}
