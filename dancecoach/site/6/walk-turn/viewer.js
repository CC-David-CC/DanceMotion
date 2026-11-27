document.querySelector('#impact').onclick=()=>{
  const trial=document.querySelector('#actuated');
  trial.pause();trial.currentTime=.78;
};

const time=document.querySelector('#time'),overlay=document.querySelector('#overlay');
const views=document.querySelector('#views'),status=document.querySelector('#status');
let revision=0;
try{
  const response=await fetch('samples.json');
  if(!response.ok)throw Error('Capture record unavailable.');
  const {samples,parents}=await response.json();
  for(const s of samples)time.add(new Option(s.time_s.toFixed(2)+' s',s.frame));
  const frame=new URLSearchParams(location.hash.slice(1)).get('frame');
  if(samples.some(s=>String(s.frame)===frame))time.value=frame;
  async function render(){
    const token=++revision,s=samples[time.selectedIndex];
    try{
      const figures=await Promise.all(Object.entries(s.views).map(async ([id,v])=>{
        const img=new Image();img.src=v.src;await img.decode();
        const canvas=document.createElement('canvas');canvas.width=img.width;canvas.height=img.height;
        canvas.style.width='100%';const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);
        if(overlay.checked){
          ctx.strokeStyle='#ffdb36';ctx.lineWidth=1.5;ctx.beginPath();
          parents.forEach((parent,j)=>{if(parent>=0){ctx.moveTo(...v.uv[parent]);ctx.lineTo(...v.uv[j]);}});
          ctx.stroke();
        }
        const fig=document.createElement('figure'),caption=document.createElement('figcaption');
        caption.textContent=id.replace('_',' ')+' · camera XYZ ('+v.camera_position_m.join(', ')+') m';
        fig.append(canvas,caption);return fig;
      }));
      if(token===revision){
        views.replaceChildren(...figures);status.textContent='Frame '+s.frame+' · pelvis XYZ ('+s.root_xyz_m.join(', ')+') m';
      }
    }catch{if(token===revision)status.textContent='Could not load these camera images.';}
  }
  const replay=document.querySelector('#replay');
  function seekReplay(){
    replay.pause();
    const seek=()=>{replay.currentTime=samples[time.selectedIndex].time_s;};
    if(replay.readyState)seek();else replay.addEventListener('loadedmetadata',seek,{once:true});
  }
  seekReplay();
  time.onchange=()=>{seekReplay();history.replaceState(null,'','#frame='+time.value);render();};
  overlay.onchange=render;await render();
}catch(error){status.textContent=error.message;}
