"""Encode both synchronized Blender views with optional truth or frozen RGB tracks."""
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
root=here.parent
out=root.parents[1]/'site/7/crossing'
scene=root/'crossing-scenes/orbit-two'
cap=scene/'blender-shared'
score=json.loads((out/'scores.json').read_text())
dense=json.loads((out/'dense-evaluation.json').read_text())
shots={(s['tick'],s['view']):s for s in json.loads((here/'dense-inputs.json').read_text())}
torso=['left_shoulder','right_shoulder','left_hip','right_hip']
public_tracks={t:[r['track'] for r in dense if r['tick']==t and r['observations']>=2] for t in range(101)}
(out/'observed-tracks.json').write_text(json.dumps(public_tracks)+'\n')
for mode in ['reference','estimated']:
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-framerate','50','-i','-','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(mode+'.mp4'))],stdin=subprocess.PIPE)
    for tick in range(101):
        combined=Image.new('RGB',(1280,480))
        for i,v in enumerate(['front','orbit']):
            shot=shots[tick,v]
            frame=Image.open(cap/v/f'{tick:04}.png').convert('RGB')
            pen=ImageDraw.Draw(frame)
            labels=[]
            if mode=='reference':
                with np.load(cap/(v+'.npz')) as f:
                    for idx,center in enumerate(f['uv_px'][tick,:,0,:]):
                        labels.append((center,score['reference_ids'][idx],['#70ffff','#ffbe76'][idx]))
            else:
                for r in dense:
                    if r['tick']!=tick or r['observations']<2:continue
                    pose=shot['poses'][r['detections'][r['views'].index(v)]]
                    center=np.mean([pose[k] for k in torso if k in pose],axis=0)
                    labels.append((center,'Track '+str(r['track']),'yellow'))
            for (x,y),label,color in labels:
                pen.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
                pen.text((x+7,y+4),label,fill=color,stroke_width=2,stroke_fill='black')
            pen.text((8,8),f'{v}   {shot["time_s"]:.2f} s',fill='white',stroke_width=2,stroke_fill='black')
            combined.paste(frame,(640*i,0))
        proc.stdin.write(combined.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
table=[]
for mode,label in [('sparse','5 Hz, 400 ms gap'),('dense','50 Hz, 40 ms gap'),('dense-gap','50 Hz, 400 ms gap'),('perfect','Reference pixels, 50 Hz, 40 ms gap')]:
    s=score['modes'][mode]
    common=s['shared_ticks']
    cells=[label,common['reported'],common['correct'],common['wrong'],common['unresolved'],
           s['switches'],s['verified_links'],sum(b['verified'] for b in s['bridges'])]
    table.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in cells)+'</tr>')
(out/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Following two dancers through a crossing</title><link rel="stylesheet" href="../../lab.css"><link rel="stylesheet" href="crossing.css">
<main><a href="../">Several dancers</a><h1>Following two dancers through a crossing</h1>
<p>Two dancers perform separately actuated movements at fixed stage positions. The left camera stays in place. The right camera moves until the dancers overlap and reverse screen order. Both views are synchronized at 50 frames per second.</p>
<label>Labels <select id="mode"><option value="reference">Reference dancer identities</option><option value="estimated">Confirmed observer tracks</option></select></label>
<button id="cross" type="button">Seek to crossing</button>
<video controls loop playsinline preload="auto" src="reference.mp4"></video>
<p>A yellow track label appears only after two nearby stereo observations. A missing label means the tracker has no confirmed association for that person.</p>
<section id="follow"><h2>Follow a track</h2>
<button id="find" type="button">Find a confirmed observation</button>
<label>Follow from this frame <select id="target"><option value="">Choose a track</option></select></label>
<p id="tracking" role="status">Pause on an observer track to select it.</p></section>
<h2>Does sampling more often help?</h2>
<p>The first four counts use the same 11 instants, with 22 possible dancer associations. Switches and verified links use every sampled instant in that run. The reference-pixel control uses exact projected joints with detection order shuffled independently in each image. A verified crossing requires the same track to match the same reference dancer on every reported observation from 0.2 s or more before the crossing to 0.2 s or more after it. The tracker can skip observations between those endpoints.</p>
<table><thead><tr><th>Rate and maximum gap</th><th>Reported</th><th>Correct</th><th>Different dancers</th><th>Unresolved</th><th>Switches</th><th>Verified links</th><th>Verified crossing tracks</th></tr></thead><tbody>'''+''.join(table)+'''</tbody></table>
<p>Across all 202 dancer observations, the evaluator found a matching torso in the fixed view 130 times and the orbiting view 92 times. Both views had the dancer at the same instant 77 times. The stereo observer paired 30 of those correctly and confirmed 23 over time. Neither dancer retained a confirmed RGB track across the crossing.</p>
<p><a href="fixed-view/">Follow the fixed view through the crossing and ask the coach about reacquisition</a></p>
<p><a href="scores.json">Measurements</a> · <a href="crossing.zip">Captures, calibration, world trajectories, reference labels and observer decisions</a></p></main><script type="module" src="crossing.js"></script></html>''')
(out/'crossing.css').write_text('video{display:block;width:100%;height:auto;margin:1rem 0}table{display:block;overflow:auto}th,td{padding:.4rem;text-align:left}\n')
with ZipFile(out/'crossing.zip','w',ZIP_DEFLATED) as z:
    for base in (scene,root/'crossing-observer',here):
        for p in sorted(base.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(root))
    for p in (root/'temporal-id/observe.py',root/'temporal-id/protocol.json',root/'pair_views.py',root/'reference_assignment.py'):
        z.write(p,p.relative_to(root))
    for p in out.glob('*.json'):z.write(p,'results/'+p.name)
