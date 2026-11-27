"""Build a timestamp-aligned, local HTML review for infer.py output."""
import argparse
import html
import json
import math
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('video',type=Path)
parser.add_argument('predictions',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
manifest=json.loads(Path(__file__).with_name('manifest.json').read_text())
rows=[json.loads(line) for line in args.predictions.read_text().splitlines()]
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',args.video]))
times=[float(f['best_effort_timestamp_time']) for f in probe['frames']]
if not times or len(times)!=len(rows):
    raise ValueError('Missing frame predictions')
frames=[]
for i,(t,row) in enumerate(zip(times,rows)):
    if i!=row['frame'] or abs(t-times[0]-row['time_s'])>1e-6 or row['checkpoint']!=rows[0]['checkpoint'] or row['size']!=rows[0]['size']:
        raise ValueError(f'Frame binding mismatch at {i}')
    points=[row['pixel_xy'][j] for j in manifest['joints']]
    if any(len(p)!=2 or not all(map(math.isfinite,p)) for p in points):
        raise ValueError('Invalid joint coordinates')
    frames.append(points)
model=next(k for k,v in manifest['weights'].items() if v==rows[0]['checkpoint'])
edges=[[manifest['joints'].index(j) for j in pair] for pair in manifest['edges']]
template=Path(__file__).with_name('overlay-template.html').read_text()
video_url=quote(os.path.relpath(args.video.resolve(),args.output.resolve().parent))
payload=dict(times=[r['time_s'] for r in rows],frames=frames,edges=edges,size=rows[0]['size'])
args.output.write_text(template.replace('VIDEO_URL',html.escape(video_url,quote=True)).replace('MODEL_NAME',model).replace('FRAME_DATA',json.dumps(payload,separators=(',',':'))))
