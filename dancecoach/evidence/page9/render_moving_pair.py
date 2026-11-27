"""Build replay media and time-scoped observations from the saved association evaluation."""
import json
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw

here=Path(__file__).resolve().parent
source=here/'moving-pair'
site=here.parents[1]/'site/9'
rows=json.loads((source/'results.json').read_text())['frames']
extended=json.loads((source/'second-search.json').read_text())
extended_pairs=[r for r in extended if r['mode']=='pair']
assert len(extended_pairs)==len(rows)
links=json.loads((source/'arm-scaled-follow.json').read_text())['assignments']
events=[]
encoder=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
    '-s','480x320','-r','10','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',
    str(site/'pair.mp4')],stdin=subprocess.PIPE)
for i,row in enumerate(rows):
    image=Image.open(source/f'{i:03}.jpg').convert('RGB')
    draw=ImageDraw.Draw(image)
    groups=row['candidates'] if row['candidates'] else [row['single']]
    for points in groups:
        for name,(x,y) in points.items():
            x,y=x*480,y*320
            color='#60e1cc' if name.startswith('left') else '#ffb867'
            draw.ellipse([x-3,y-3,x+3,y+3],fill=color)
    encoder.stdin.write(image.tobytes())
    alternate=extended_pairs[i]
    assert alternate['frame']==f'{i:03}.jpg' and alternate['initial']==row['detected']
    events.append(dict(crop_search_shoulder_only_link=links['shoulders_only'][i] is not None,
        crop_search_arm_scaled_link=links['shoulders_and_upper_arms'][i] is not None,crop_search_pose_count=alternate['extended'],id=f'sample-{i}',capture_s=row['time_s'],available_s=row['time_s'],
        poses_detected=row['detected'],pair_linked_to_previous_sample=row['assignment'] is not None))
encoder.stdin.close()
if encoder.wait():raise RuntimeError('Video encoding failed')
(site/'pair.json').write_text(json.dumps(events,indent=2)+'\n')
