"""Verify edited playback timing and score the frozen camera-only order rule."""
import json
import subprocess
from PIL import Image
import numpy as np
from count_observed_waves import here,count
from wave_timing_rules import decision,trailing_median

site=here.parents[2]/'site/6'
root=here/'arm-heatmap-transfer'
trial,=(here.parent/'frozen-bank-01/right-wave-261125714').glob('*d675-arm-gravity*thigh1.1*quadratic-lean')
def timing(track):
    record=count(track)
    return dict(crossings_s=record['crossings'],paired_crossings_s=[e['crossing_s'] for e in record['repetitions']])

report={}
for repeats in (6,18):
    folder=root/'bank714-scaled'/f'hold-{repeats}'
    branches={}
    for pair in ('original','varied'):
        with np.load(folder/f'{pair}-arm-flow.npz') as data:
            xyz=data['xyz']
        raw=timing(xyz)
        branches[pair]=dict(decision=decision(raw,timing(trailing_median(xyz))),raw=raw)
    orders=[r['decision'].get('longer') for r in branches.values()]
    consensus=orders[0] if orders[0]==orders[1] else None
    frozen=dict(branches=branches,consensus_longer=consensus)
    (folder/'ordering.json').write_text(json.dumps(frozen,indent=2)+'\n')
    ticks=np.load(folder/'source-ticks.npy')
    with np.load(trial/'motion.npz') as motion:
        truth=motion['positions_y_up'][ticks][:,[16,17,19,21],:][:,:,[0,2,1]].copy()
    truth[:,:,1]*=-1
    pairs=timing(truth)['paired_crossings_s']
    expected=[round((end-start)*1000) for start,end in pairs]
    assert expected==([520,520] if repeats==6 else [760,520])
    movie=f'wave-hold-{repeats}.mp4'
    encoder=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','640x320','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/movie)],stdin=subprocess.PIPE)
    for tick in ticks:
        canvas=Image.new('RGB',(640,320))
        for i,view in enumerate(('front','oblique')):
            with Image.open(root/'bank714-gray'/view/f'frame-{tick+1:04}.png') as im:
                canvas.paste(im.convert('RGB'),(320*i,0))
        encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
    report[movie]=dict(played_frames=len(ticks),extra_hold_s=repeats/50,source_tick=50,reference_pairs_s=pairs,
                       reference_intervals_ms=expected,**frozen)
print(json.dumps(report))
(site/'wave-playback-controls.json').write_text(json.dumps(report,indent=2)+'\n')
