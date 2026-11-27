import {reconstructPoint} from './stereo-arm.js';

export function repeatWristReview(saved,cal,originals,floor,modelWrists=[]){
  const section=document.createElement('section'),start=document.createElement('button');
  start.textContent='Repeat wrist taps on clean frames';section.append(start);
  start.onclick=()=>{
    const dialog=document.createElement('dialog'),heading=document.createElement('h3'),instruction=document.createElement('p');
    dialog.className='repeat-wrist';heading.textContent='Repeat the '+saved.side+' wrist measurement';
    instruction.textContent='Hand the screen to the reviewer. Tap the same dancer’s '+saved.side+' wrist in each frozen image.';
    const who=document.createElement('select'),label=document.createElement('label');
    who.add(new Option('Choose reviewer',''));who.add(new Option('Second reviewer','second'));who.add(new Option('Same reviewer','same'));
    label.append('Who is making these taps? ',who);
    const frames=document.createElement('div');frames.className='phrase-views';
    const taps=[null,null],confirm=document.createElement('button'),cancel=document.createElement('button'),status=document.createElement('output');
    confirm.textContent='Compare selections';cancel.textContent='Cancel repeat';
    const keep=document.createElement('button');
    keep.textContent='Keep image measurements';keep.hidden=true;
    const ready=()=>{keep.hidden=true;confirm.disabled=!who.value || !taps.every(Boolean);};
    who.onchange=ready;ready();
    const canvases=originals.map((image,i)=>{
      const figure=document.createElement('figure'),cap=document.createElement('figcaption'),c=document.createElement('canvas');
      c.width=image.width;c.height=image.height;
      cap.textContent='Camera '+(i+1)+' · frame '+saved.frames[i];figure.append(c,cap);frames.append(figure);
      const ctx=c.getContext('2d');ctx.putImageData(image,0,0);
      c.onclick=e=>{
        const rect=c.getBoundingClientRect();
        taps[i]=[(e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height];
        ctx.putImageData(image,0,0);ctx.beginPath();ctx.arc(taps[i][0]*c.width,taps[i][1]*c.height,6,0,2*Math.PI);
        ctx.lineWidth=2;ctx.strokeStyle='#00ffff';ctx.stroke();status.textContent='';ready();
      };
      return c;
    });
    dialog.append(heading,instruction,label,frames,confirm,keep,cancel,status);section.append(dialog);
    cancel.onclick=()=>dialog.close();dialog.onclose=()=>dialog.remove();
    dialog.showModal();
    function finish(imageOnly){
      const point=reconstructPoint(cal,taps);
      if(!point && !imageOnly){status.textContent='The camera rays disagree. Adjust the taps or keep their image measurements.';keep.hidden=false;return;}
      const distance=point?Math.hypot(...point.xyz.map((v,i)=>v-saved.xyz_camera1_mm[i]))/10:null;
      const offsets=taps.map((p,i)=>Math.hypot(...p.map((v,j)=>(v-saved.points[i][j])*cal.sizes[i][j])));
      const repeat={reviewer:who.value,points:taps,offsets_px:offsets,method:'clean frozen frames without original taps or model overlays'};
      if(point){
        Object.assign(repeat,{xyz_camera1_mm:point.xyz,separation_cm:distance,reprojection_px:point.error});
        saved.repeat=repeat;
      }else{
        repeat.reason='stereo geometry check failed';
        saved.image_repeat=repeat;
      }
      const comparisons=modelWrists.map((candidate,i)=>{
        if(!candidate)return null;
        const offset=candidate.point.map((v,j)=>(v-taps[i][j])*cal.sizes[i][j]);
        return {...candidate,frame:saved.frames[i],image_size:cal.sizes[i],offset_px:Math.hypot(...offset)};
      });
      if(comparisons.some(Boolean))repeat.model_comparisons=comparisons;
      if(point && saved.floor && floor){
        const height=(floor.offset_mm+floor.normal.reduce((sum,n,k)=>sum+n*point.xyz[k],0))/10;
        repeat.signed_height_cm=Number(height.toFixed(1));
      }
      const title=document.createElement('p');
      title.textContent=(who.value==='second'?'Second reviewer':'Same reviewer')+(point?' · reconstructed positions differ by '+distance.toFixed(1)+' cm on the same frames.':' · image measurements retained. The camera rays disagreed.')+
        ' Camera tap offsets: '+offsets.map(x=>x.toFixed(1)+' px').join(' / ')+'.';
      if(repeat.signed_height_cm!=null)title.textContent+=' Repeat floor height '+repeat.signed_height_cm.toFixed(1)+' cm.';
      if(repeat.model_comparisons){
        const readings=comparisons.map((c,i)=>'camera '+(i+1)+' '+(c?c.offset_px.toFixed(1)+' px':'unavailable'));
        title.textContent+=' Model-to-repeat wrist distance: '+readings.join(', ')+'.';
      }
      canvases.forEach((c,i)=>{
        c.onclick=null;const ctx=c.getContext('2d');ctx.beginPath();
        ctx.arc(saved.points[i][0]*c.width,saved.points[i][1]*c.height,7,0,2*Math.PI);ctx.strokeStyle='yellow';ctx.lineWidth=2;ctx.stroke();
        if(comparisons[i]){
          const [x,y]=comparisons[i].point.map((v,j)=>v*(j?c.height:c.width));
          ctx.beginPath();ctx.moveTo(x-6,y);ctx.lineTo(x+6,y);ctx.moveTo(x,y-6);ctx.lineTo(x,y+6);
          ctx.strokeStyle='#d782ff';ctx.stroke();
        }
      });
      const result=document.createElement('details'),summary=document.createElement('summary');
      result.className='repeat-comparison';summary.textContent='View both selections · original yellow, repeat cyan';if(repeat.model_comparisons)summary.textContent+=', model purple cross';result.append(summary,frames);
      dialog.close();section.replaceChildren(title,result);
    }
    confirm.onclick=()=>finish(false);keep.onclick=()=>finish(true);
  };
  return section;
}
