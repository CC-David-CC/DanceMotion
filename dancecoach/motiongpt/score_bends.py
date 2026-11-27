"""Compare bend depths from the realized joints in world and calibrated image coordinates."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
suite = root / 'standing-set'
camera_file = suite / 'raise-right/standing-controller-50hz-d450-arm-gravity-body0.9-arm1.05-scaled-gains/blender-views/calibration-and-joints.json'
views = json.loads(camera_file.read_text())['views']
output = root.parent / 'site/6'
panels = []
results = []
for folder in sorted((suite/'candidates/stand-261125410').glob('*scaled-gains-bend')):
    report = json.loads((folder/'report.json').read_text())
    source = np.load(folder/'motion.npz')
    t = source['time_s']
    pose = source['positions_y_up']
    upper = pose[:, 4] - pose[:, 1]
    lower = pose[:, 7] - pose[:, 4]
    thigh = np.linalg.norm(upper,axis=1)
    angle = np.rad2deg(np.arccos(np.clip((upper*lower).sum(1) / (thigh*np.linalg.norm(lower,axis=1)), -1, 1)))
    baseline = (t >= .5) & (t <= 1)
    hips = pose[:,1:3,1].mean(1)
    depth = (hips[baseline].mean()-hips)/thigh[baseline].mean()
    loads = source['ground_normal_N_left_right_other']
    label = next(part for part in ('torso','thigh','shin') if report[part+'_ratio'] == 1.1)
    record = dict(segment=label, trial=folder.name, frames=len(t), bilateral_sole_only_frames=int(
        ((loads[:, :2].min(1)>0) & (loads[:,2]==0)).sum()), left_peak_knee_deg=float(angle.max()),
        peak_drop_thigh_lengths=float(depth.max()), final_drop_thigh_lengths=float(depth[-1]), views={})
    world = pose[:,:,[0,2,1]].copy()
    world[:,:,1] *= -1
    xyz1 = np.concatenate([world,np.ones((*world.shape[:2],1))],axis=2)
    for view in ('front','oblique'):
        cam = views[view]
        clip = xyz1 @ (np.array(cam['projection']) @ np.array(cam['world_to_camera'])).T
        pixels = 160*(1+clip[:,:,:2]/clip[:,:,3,None])
        pixels[:,:,1] = 320-pixels[:,:,1]
        hip_y = pixels[:,1:3,1].mean(1)
        length = np.linalg.norm(pixels[:,1:3]-pixels[:,4:6],axis=2)[baseline].mean()
        projected = (hip_y-hip_y[baseline].mean())/length
        record['views'][view] = dict(peak_drop_projected_thigh_lengths=float(projected.max()),
                                     peak_time_s=float(t[projected.argmax()]))
        panels.append((label, view, pixels))
    results.append(record)
assert len(results)==3
(output/'bend-depths.json').write_text(json.dumps(results,indent=2)+'\n')
chains = [(10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(20,18,16,9,17,19,21)]
with subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x640','-r','50',
                       '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',
                       str(output/'bend-proportions.mp4')],stdin=subprocess.PIPE) as encoder:
    for frame in range(len(t)):
        image = Image.new('RGB',(960,640),'#10191f')
        draw = ImageDraw.Draw(image)
        for i,(label,view,pixels) in enumerate(panels):
            x,y = (i//2)*320,(i%2)*320
            points = [tuple(point+[x,y]) for point in pixels[frame]]
            draw.text((x+10,y+8),f'{label} +10% | {view}', fill='white')
            for chain in chains:
                draw.line([points[j] for j in chain], fill='#82d4cb', width=4)
            for j in (1,2,4,5,7,8):
                a,b = points[j]
                draw.ellipse((a-3,b-3,a+3,b+3),fill='#ffc56c')
        encoder.stdin.write(image.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('Video encoding failed')
