const select=document.querySelector('#window'), container=document.querySelector('#frames');
const requested=new URLSearchParams(location.search).get('window');
if([...select.options].some(o=>o.value===requested))select.value=requested;
try{
  const response=await fetch('windows.json');
  if(!response.ok)throw Error();
  const windows=await response.json();
  function render(){
    const w=windows[select.value], title=document.createElement('h2');
    title.textContent=select.selectedOptions[0].text+' · '+w.start_s.toFixed(2)+'–'+w.end_s.toFixed(2)+' s';
    container.replaceChildren(title);
    for(const frame of w.frames){
      const fig=document.createElement('figure'), img=document.createElement('img'), cap=document.createElement('figcaption');
      fig.style.margin='1rem 0';
      cap.textContent=frame.time_s.toFixed(2)+' s';
      img.src=frame.image;img.alt='Synchronized front and oblique views at '+cap.textContent;
      img.style.width='100%';fig.append(cap,img);container.append(fig);
    }
  }
  select.onchange=()=>{history.replaceState(null,'','?'+new URLSearchParams({window:select.value}));render();};
  render();
}catch{container.textContent='Could not load the saved windows.';}
