
const select=document.querySelector('#sample'),image=document.querySelector('#pair'),result=document.querySelector('#result');
try{
  const response=await fetch('results.json');if(!response.ok)throw Error();
  const {samples}=await response.json();
  for(const s of samples)select.add(new Option((s.scene.includes('_a-')?'Arm sweeps':'Small steps')+' · '+s.view+' · '+s.time_s.toFixed(2)+' s',s.image));
  select.value=samples.find(s=>s.image===new URLSearchParams(location.search).get('sample'))?.image || samples[0].image;
  let version=0;
  async function display(){
    const token=++version,s=samples[select.selectedIndex],loaded=new Image();
    loaded.src=s.image;await loaded.decode();if(token!==version)return;
    image.src=loaded.src;
    const describe=w=>Object.entries(w).map(([side,status])=>side.replace('_wrist','')+' '+status.replaceAll('_',' ')).join(', ');
    result.textContent='With group: '+describe(s.shared.wrists)+'. Alone: '+describe(s.isolated.wrists)+'.';
    history.replaceState(null,'','?'+new URLSearchParams({sample:s.image}));
  }
  select.onchange=()=>display().catch(()=>{result.textContent='Image unavailable.';});await display();
}catch{result.textContent='Comparison unavailable.';}
