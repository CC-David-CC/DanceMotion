"""Package the frames supporting each model-selected and reference-selected 0.4 s window."""
import json
from pathlib import Path
from PIL import Image

here=Path(__file__).resolve().parent
lab=here.parents[3]/'site/6'
dest=lab/'wrist-hold/equal'
dest.mkdir(parents=True,exist_ok=True)
source=here/'equal-rate'
result=json.loads((source/'results.json').read_text())['results']['right']
catalog=json.loads((lab/'events.json').read_text())
windows={}
for take,record in result['takes'].items():
    cap=source/take/'capture'
    shots=json.loads((cap/'scene.json').read_text())['shots']
    for kind in ('learned','sampled_reference'):
        w=record[kind]
        key=f'{take}-{kind}'
        frames=[s for s in shots if s['view']=='front' and w['start_s']<=round(s['time_s'],2)<=w['end_s']]
        assert len(frames)==3
        windows[key]=dict(start_s=w['start_s'],end_s=w['end_s'],frames=[])
        for s in frames:
            tick=s['tick']
            filename=f'{take}-{tick}.webp'
            pair=Image.new('RGB',(960,360))
            for i,view in enumerate(('front','orbit')):
                with Image.open(cap/view/f'{tick:04d}.png') as frame:
                    pair.paste(frame.convert('RGB').resize((480,360),Image.Resampling.LANCZOS),(480*i,0))
            pair.save(dest/filename,quality=88)
            windows[key]['frames'].append(dict(time_s=round(s['time_s'],2),image=filename))
        method='model' if kind=='learned' else 'MuJoCo world-height reference at camera times'
        event=dict(id='equal-rate-'+key, session='Equal-duration 0.40 second right wrist holds sampled at 5 Hz',
                   label=f'{take} {method} interval and measured retry difference at equal duration',
                   video='wrist-hold/equal/',window=key,take=take,start_s=w['start_s'],end_s=w['end_s'],
                   subject='simulated dancer, right wrist',producer=method,
                   sample_times_s=[f['time_s'] for f in windows[key]['frames']],lowest_height_in_selected_window=round(w['level'],3),
                   retry_minus_original=round(result['retry_minus_original'][kind],3),
                   units='world vertical physical arm lengths above shoulder',
                   comparison='Highest minimum over three samples separated by 0.20 s. The model places the retry lower. Its magnitude and original interval differ from the simulation.')
        catalog['events']=[e for e in catalog['events'] if e['id']!=event['id']]
        catalog['events'].append(event)
(dest/'windows.json').write_text(json.dumps(windows,indent=2)+'\n')
(lab/'events.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')
