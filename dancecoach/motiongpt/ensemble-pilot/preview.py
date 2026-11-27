"""Render identity-coloured kinematic previews of the six retained world-space scenes."""
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np

root=Path(__file__).resolve().parent
site=root.parents[1]/'site/6'
inventory=json.loads((root/'inventory.json').read_text())
chains=((0,2,5,8,11),(0,1,4,7,10),(0,3,6,9,12,15),(9,14,17,19,21),(9,13,16,18,20))
colors=[(95,211,255),(191,134,251),(131,230,151),(247,188,101),(118,136,255),
        (234,202,151),(221,145,199),(137,234,207),(205,214,121),(179,170,250)]
links={}
for scene in inventory['scenes']:
    folder=root/'scenes'/scene['scene']
    with np.load(folder/'world-motion.npz') as data:
        xyz=data['positions_y_up']
    # Frontal elevated orthographic camera with the same transform for every tick.
    u=.94*xyz[...,0]+.34*xyz[...,2]
    v=-.88*xyz[...,1]-.47*(.94*xyz[...,2]-.34*xyz[...,0])
    plane=np.stack((u,v),axis=-1)
    lo=plane.min(axis=(0,1,2));hi=plane.max(axis=(0,1,2))
    scale=np.min(np.array([856,410])/np.maximum(hi-lo,1e-8))
    pixels=np.rint((plane-(lo+hi)/2)*scale+[480,272]).astype(int)
    filename='motiongpt-'+scene['scene']+'.mp4'
    encoder=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','20',
                              '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/filename)],stdin=subprocess.PIPE)
    n=len(scene['tracks'])
    for frame,poses in enumerate(pixels):
        image=np.full((540,960,3),(32,27,22),np.uint8)
        for i,pose in enumerate(poses):
            for chain in chains:
                cv2.polylines(image,[pose[list(chain)].astype(np.int32)],False,colors[i],3,cv2.LINE_AA)
            cv2.circle(image,tuple(pose[15]),5,colors[i],-1,cv2.LINE_AA)
            cv2.putText(image,scene['tracks'][i]['id'],tuple(pose[15]+[6,-6]),cv2.FONT_HERSHEY_SIMPLEX,.45,colors[i],1,cv2.LINE_AA)
        title='Arm sweeps and sway' if scene['scene'].startswith('ensemble_a') else 'Small steps and weight shifts'
        cv2.putText(image,f'Prompt: {title}   |   {n} dancer'+('s' if n>1 else ''),(14,29),cv2.FONT_HERSHEY_SIMPLEX,.68,(240,240,240),1,cv2.LINE_AA)
        cv2.putText(image,f'Generated reference   |   {frame/20:.2f} s',(14,520),cv2.FONT_HERSHEY_SIMPLEX,.55,(225,225,225),1,cv2.LINE_AA)
        encoder.stdin.write(image.tobytes())
    encoder.stdin.close()
    if encoder.wait():raise RuntimeError('Preview encoder failed')
    links.setdefault(title,[]).append(f'<a href="{filename}">{n} dancer'+('s' if n>1 else '')+'</a>')
with ZipFile(site/'motiongpt-ensemble-targets.zip','w',ZIP_DEFLATED) as z:
    for p in [root/'inventory.json',*sorted(root.glob('ensemble_*/*.npz')),*sorted(root.glob('ensemble_*/generation.json')),
              *sorted(root.glob('scenes/*/world-motion.npz')),*sorted(root.glob('scenes/*/scene.json'))]:
        z.write(p,p.relative_to(root))
page=site/'index.html'
html=page.read_text()
begin='<!-- MotionGPT ensembles -->';end='<!-- end MotionGPT ensembles -->'
if begin in html:
    html=html[:html.index(begin)]+html[html.index(end)+len(end):]
idx=html.index('</main>')
section='<section><h2>Generated group dance targets</h2><p>MotionGPT sampled ten seeds per prompt, yielding '+str(inventory['unique_source_motions'])+' distinct motions across twenty samples. Identical outputs share a source hash. Each dancer keeps its assigned source and identity as the group grows. The previews use native 20 Hz joint positions. Physics and dance technique have yet to be evaluated for these performances.</p>'
section+=''.join('<p>'+title+' · '+', '.join(items)+'</p>' for title,items in links.items())
section+='<p><a href="ensemble-views/">Inspect five synchronized Blender camera views</a></p><a href="motiongpt-ensemble-targets.zip" download>Download the source motions, world-space scenes and provenance</a></section>'
page.write_text(html[:idx]+begin+section+end+html[idx:])
