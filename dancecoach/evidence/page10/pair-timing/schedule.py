"""Replay seeded camera delivery schedules in Chromium using the shipped pair selector."""
from pathlib import Path
import json
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

here=Path(__file__).resolve().parent
rng=np.random.default_rng(261125975)
lengths={'left911small':240,'right402':290,'451small':450}
schedules=[]
for sequence,length in lengths.items():
    for stride,offset in [(1,0),(10,0),(10,4)]:
        for delayed in (0,1):
            for repeat in range(6):
                streams=[]
                for slot in (0,1):
                    events=[]
                    ticks=range(offset if slot==1 else 0,length,stride)
                    for i in ticks:
                        if rng.random()<.02:continue
                        delivery=i+(int(rng.integers(1,5)) if slot==delayed else 0)
                        events.append([delivery,i])
                    streams.append(sorted(events))
                schedules.append(dict(seq=sequence,stride=stride,offset=offset,delayed=delayed,repeat=repeat,
                    streams=streams,queries=list(range(0,length,stride))))
options=webdriver.ChromeOptions()
options.add_argument('--headless=new');options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    assert b.find_element('id','align-recent')
    b.execute_async_script("""const done=arguments[0];import('./stereo-arm.js').then(m=>{window.choose=m.recentAlignedPair;done(true)}).catch(e=>done(String(e)))""")
    js="""
    return arguments[0].map(s=>{
      const streams=[[],[]], cursor=[0,0], rows=[];
      for(const now of s.queries){
        for(let slot=0;slot<2;slot++){
          const list=streams[slot],events=s.streams[slot];
          while(cursor[slot]<events.length && events[cursor[slot]][0]<=now){
            const [delivery,tick]=events[cursor[slot]++];
            if(list.length && tick<=list.at(-1).seq)continue;
            list.push({seq:tick,ms:20*tick,error:2,delivery,source:'lens',size:[320,320]});
            if(list.length>12)list.shift();
          }
        }
        const [a,b]=streams.map(v=>v.at(-1));
        if(!a||!b){rows.push([now,null,null,null]);continue;}
        const closest=streams[1].reduce((best,v)=>Math.abs(a.ms-v.ms)<Math.abs(a.ms-best.ms)?v:best);
        const buffered=window.choose(...streams);
        rows.push([now,[a.seq,b.seq],[a.seq,closest.seq],buffered?.map(v=>v.seq)??null]);
      }return rows;
    });
    """
    for i in range(0,len(schedules),6):
        batch=schedules[i:i+6]
        for s,rows in zip(batch,b.execute_script(js,batch),strict=True):s['pairs']=rows
(here/'schedules.json').write_text(json.dumps(schedules,separators=(',',':'))+'\n')
