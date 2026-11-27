const take=document.querySelector('#take'), slider=document.querySelector('#sample');
const params=new URLSearchParams(location.search);
if(params.get('take')==='retry')take.value='retry';
const requested=Number(params.get('sample'));
slider.value=params.has('sample') && Number.isInteger(requested) && requested>=0 && requested<=11
  ? requested : take.value==='original'?6:3;
try {
  const response=await fetch('samples.json');
  if(!response.ok)throw Error();
  const samples=await response.json();
  function show(){
    const i=Number(slider.value);
    const {time_s,estimate}=samples[take.value][i];
    document.querySelector('#views').src=take.value+'-'+i+'.webp';
    document.querySelector('#reading').textContent='Sample '+(i+1)+' of 12 · '+time_s.toFixed(2)+' s · '+
      (estimate===null?'Right wrist estimate unavailable.':'Right wrist height relative to shoulder: '+estimate.toFixed(3)+' physical arm lengths.');
  }
  slider.oninput=show;
  take.onchange=()=>{slider.value=take.value==='original'?6:3;show();};
  show();
}catch{document.querySelector('#reading').textContent='Could not load the wrist measurements.';}
