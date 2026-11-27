"""Publish linked camera samples and the observed three-sample comparison."""
from pathlib import Path
import json
from PIL import Image

here=Path(__file__).resolve().parent
lab=here.parents[3]/'site/6'
site=lab/'wrist-hold'
site.mkdir(exist_ok=True)
support=json.loads((here/'peak-support.json').read_text())
comparison=next(r for r in support['comparisons'] if r['layout']=='rotated' and r['side']=='right' and r['consecutive_samples']==3)
catalog=json.loads((lab/'events.json').read_text())
index={}
for take,cap in [('original',here/'rotated/capture'),('retry',here.parent/'reserved-raises/reserved-2611253102/capture')]:
    trace=next(r for r in support['traces'] if (r['layout'],r['side'],r['take'])==('rotated','right',take))
    index[take]=[dict(time_s=round(t,2), estimate=v) for t,v in zip(trace['times'],trace['model'],strict=True)]
    for tick in range(len(index[take])):
        pair=Image.new('RGB',(960,360))
        for i,view in enumerate(('front','orbit')):
            with Image.open(cap/view/f'{tick:04d}.png') as frame:
                pair.paste(frame.convert('RGB').resize((480,360),Image.Resampling.LANCZOS),(480*i,0))
        pair.save(site/f'{take}-{tick}.webp',quality=88)
    sample=trace['model'].index(None) if take=='original' else comparison['model'][take]['ticks'][0]
    event=dict(id='right-hold-gap-'+take,session='Right wrist sustained height across the rotated-camera original and retry',
               label=take.capitalize()+' right wrist coverage and three-consecutive-sample height',
               subject='single simulated dancer, right wrist', producer='Frozen grouped two-view elevation regressor',
               video='wrist-hold/',take=take,sample=sample,start_s=index[take][sample]['time_s'],
               end_s=index[take][sample]['time_s'] if take=='original' else comparison['model']['retry']['interval_s'][1],
               measured=sum(v is not None for v in trace['model']),total=12,
               observed_three_sample_window=comparison['model'][take],
               apparent_retry_minus_original=round(comparison['model']['change'],3),
               units='physical arm lengths above the right shoulder',
               interpretation='The model cannot establish that the dancer held the retry higher. The original wrist estimate is missing at 3.82 s. Three adjacent samples also span different durations in the two takes.')
    catalog['events']=[e for e in catalog['events'] if e['id']!=event['id']]
    catalog['events'].append(event)
(site/'samples.json').write_text(json.dumps(index,indent=2)+'\n')
(lab/'events.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')
