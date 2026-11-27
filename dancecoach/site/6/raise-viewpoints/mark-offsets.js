const section=document.getElementById('mark-offsets');
async function loadMarks(){
  const response=await fetch(new URL('mark-offsets.json',import.meta.url));
  if(!response.ok)throw Error();
  const report=await response.json();
  const picks=[...section.querySelectorAll('select')];
  const canvases=[...section.querySelectorAll('canvas')];
  const images=await Promise.all(report.views.map(async view=>{
    const image=new Image();
    image.src=new URL('initial-'+view+'.jpg',import.meta.url);
    await image.decode();
    return image;
  }));
  function display(){
    picks.forEach((picker,i)=>{
      const [dx,dy]=report.offsets[picker.value];
      const [x,y]=report.seeds[i];
      const canvas=canvases[i], image=images[i];
      canvas.width=image.width;canvas.height=image.height;
      const ctx=canvas.getContext('2d');
      ctx.drawImage(image,0,0);
      ctx.strokeStyle='cyan';ctx.lineWidth=2;
      ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.stroke();
      ctx.strokeStyle='yellow';ctx.beginPath();
      ctx.moveTo(x+dx-6,y+dy);ctx.lineTo(x+dx+6,y+dy);
      ctx.moveTo(x+dx,y+dy-6);ctx.lineTo(x+dx,y+dy+6);ctx.stroke();
    });
    const row=report.cases.find(r=>r.camera488===picks[0].value && r.camera662===picks[1].value);
    const peak=row.peak_error_cm===null?'No accepted wrist at the peak.':'Peak wrist error '+row.peak_error_cm.toFixed(2)+' cm.';
    section.querySelector('output').textContent=row.accepted+' of '+report.sample_count+' subsequent frames passed the stereo check. '+
      row.within_5cm+' were within 5 cm of the simulated wrist. '+peak;
  }
  picks.forEach(select=>{
    for(const key of Object.keys(report.offsets))select.add(new Option(key==='center'?'Exact mark':key+' px',key));
    select.onchange=display;
  });
  display();
}
section.addEventListener('toggle',()=>{
  if(section.open && !section.dataset.started){
    section.dataset.started='1';
    loadMarks().catch(()=>{delete section.dataset.started;section.querySelector('output').textContent='Could not load the saved trials. Reopen to retry.';});
  }
});
