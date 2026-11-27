"""Compare projected wrist height and calibrated stereo on the saved overhead trial."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

root=Path(__file__).resolve().parent
site=root.parents[2]/'site/6'
trial=next((root/'head-relative-0.9').glob('standing-controller-*'))
views=trial/'blender-views'
metadata=json.loads((views/'calibration-and-joints.json').read_text())
with np.load(trial/'motion.npz') as a:
    time=a['time_s']
    xyz=a['positions_y_up'][:,:,[0,2,1]].copy()
    xyz[:,:,1]*=-1
np.testing.assert_allclose(metadata['time_s'],time)
truth=xyz[:,20,2]-xyz[:,15,2]
design=[]
projections=[]
for name in ('front','low-side'):
    view=metadata['views'][name]
    width,height=view['resolution']
    px=np.asarray(view['pixels'])[:,[15,20]]
    projections.append(px)
    # Encode each observed joint as the center of its containing raster pixel.
    ndc=(np.floor(px)+.5)/[width,height]*[2,-2]+[-1,1]
    mat=np.array(view['projection'])@view['world_to_camera']
    design.extend(ndc[:,:,i,None]*mat[3]-mat[i] for i in (0,1))
_,_,vh=np.linalg.svd(np.stack(design,axis=2))
homogeneous=vh[:,:,-1]
estimated=homogeneous[:,:,:3]/homogeneous[:,:,3:]
heights=estimated[:,1,2]-estimated[:,0,2]
signs=[px[:,0,1]-px[:,1,1] for px in projections]
contradiction=(truth>0)&(signs[0]>2)&(signs[1]<-2)
example=int(np.where(contradiction,truth,-np.inf).argmax())
assert contradiction[example]
filename='overhead-camera-height.mp4'
cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x380','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/filename)]
hashes={}
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    for i,t in enumerate(time):
        im=Image.new('RGB',(640,380),'#121a20')
        draw=ImageDraw.Draw(im)
        for k,name in enumerate(('front','low-side')):
            file=views/name/f'frame-{i+1:04}.png'
            hashes[str(file.relative_to(views))]=hashlib.sha256(file.read_bytes()).hexdigest()
            with Image.open(file) as src:
                assert src.size==(320,320)
                im.paste(src.convert('RGB'),(320*k,24))
            draw.text((8+k*320,6),f'{name} | wrist minus head: {signs[k][i]:+.1f} px',fill='white')
            for (x,y),color in zip(projections[k][i],('#00e8ff','#ffad58')):
                cx,cy=x+320*k,y+24
                draw.ellipse((cx-4,cy-4,cx+4,cy+4),outline=color,width=2)
        draw.text((8,354),f'{t:.2f} s   MuJoCo: {truth[i]*100:+.1f} cm   Two-view estimate: {heights[i]*100:+.1f} cm',fill='white')
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    if ff.wait(): raise RuntimeError('encoder failed')
(views/'rgb-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
rows=[dict(time_s=t,world_clearance_m=h,stereo_clearance_m=est,front_px=f,low_side_px=low)
      for t,h,est,f,low in zip(time,truth,heights,*signs)]
summary=dict(frames=len(time),world_above_frames=int((truth>0).sum()),
            projected_above_frames=[int((s>0).sum()) for s in signs],
            projection_disagreement_frames=[int(((s>0)!=(truth>0)).sum()) for s in signs],
            stereo_sign_disagreement_frames=int(((heights>0)!=(truth>0)).sum()),
            stereo_mean_absolute_height_error_mm=float(np.abs(heights-truth).mean()*1000),
            stereo_max_absolute_height_error_mm=float(np.abs(heights-truth).max()*1000),
            method='Synchronized calibrated Blender cameras. Stereo triangulates two ground-truth projected joints rounded to pixel centers in each view. This isolates camera geometry and quantization. Image detection and occlusion handling are untested.',
            view_order=['front','low-side'])
(site/'overhead-camera-height.json').write_text(json.dumps(dict(summary=summary,frames=rows),indent=2)+'\n')
event=dict(id='camera-height-disagreement',session='Overhead camera perspective and stereo',subject='Smaller simulated dancer, adjusted left raise',video=filename,label='Same wrist from the front and low side',start_s=time[example],end_s=min(time[example]+.5,len(time)/50),example=rows[example],**summary)
p=site/'events.json'
catalog=json.loads(p.read_text())
catalog['events']=[e for e in catalog['events'] if e['id']!=event['id']]+[event]
p.write_text(json.dumps(catalog,indent=2)+'\n')
print(summary, rows[example])
