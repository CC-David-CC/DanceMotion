"""Trace the saved unilateral performance and score its frozen full-frame wrist estimates."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

here = Path(__file__).resolve().parent
root = here.parents[1]
site = root/'site/6/ensemble-views'
source = root/'motiongpt/standing-set/candidates/raise-right-261125471'
run = source/'standing-controller-50hz-d450-world-arms2x'
clip = here/'raise-right-471-two-views.mp4'
calibration = json.loads((run/'blender-views/calibration-and-joints.json').read_text())
source_pose = np.load(source/'motion.npz')['positions_y_up']
sim = np.load(run/'motion.npz')['positions_y_up']
stored = np.load(here/'raise-crop-landmarks.npz')
original = json.loads((here/'raise-crop-results.json').read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert digest(clip) == original['trials']['seed471']['video_sha256']
def anatomical_check(pose):
    # Toes point forward on this planted-feet fixture. Forward cross up points right.
    forward = (pose[:,10:12] - pose[:,7:9]).mean(axis=1)
    lateral = np.cross(forward, [0,1,0])
    shoulder_axis = pose[:,17] - pose[:,16]
    cosine = (lateral*shoulder_axis).sum(axis=1)/(np.linalg.norm(lateral,axis=1)*np.linalg.norm(shoulder_axis,axis=1))
    return dict(min_right_alignment=float(cosine.min()), median_right_alignment=float(np.median(cosine)),
                left_peak_above_shoulder_m=float((pose[:,20,1]-pose[:,16,1]).max()),
                right_peak_above_shoulder_m=float((pose[:,21,1]-pose[:,17,1]).max()))

video = np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(clip),'-f','rawvideo','-pix_fmt','rgb24','-']),np.uint8).reshape(-1,640,320,3)
images = [Image.fromarray(x) for x in video]
result = dict(seed=261125471, source=anatomical_check(source_pose), realized=anatomical_check(sim),
              model_sha256=original['model_sha256'], video_sha256=digest(clip), source_sha256=digest(source/'motion.npz'),
              realized_sha256=digest(run/'motion.npz'), views={})
rotation = np.array([[1,0,0],[0,0,-1],[0,1,0]])
assert np.linalg.det(rotation)==1
for stage in (result['source'],result['realized']):
    assert stage['min_right_alignment']>.9 and stage['right_peak_above_shoulder_m']>0>stage['left_peak_above_shoulder_m']
world = sim@rotation.T
for v,name in enumerate(('front','oblique')):
    camera = calibration['views'][name]
    projection = np.array(camera['projection'])@camera['world_to_camera']
    projected = world@projection[:,:3].T + projection[:,3]
    pixels = (1+projected[:,:,:2]/projected[:,:,3:]*[1,-1])*np.array(camera['resolution'])/2
    residual = np.linalg.norm(pixels-np.array(camera['pixels']),axis=-1).max()
    assert residual<.001
    sample = pixels[::10]
    np.testing.assert_allclose(sample[:,[17,19,21]],stored[f'seed471_{name}_truth'],atol=.001)
    right = stored[f'seed471_{name}_margin_0'][:,2]
    valid = np.isfinite(right).all(axis=1)
    dr = np.linalg.norm(right-sample[:,21],axis=1)
    dl = np.linalg.norm(right-sample[:,20],axis=1)
    assert len(right)==len(images)
    result['views'][name]=dict(frames=len(right), right_wrist_predictions=int(valid.sum()),
        nearer_correct=int((dr<dl).sum()), nearer_opposite=int((dl<dr).sum()),
        median_correct_error_px=float(np.median(dr[valid])),median_opposite_error_px=float(np.median(dl[valid])),
        max_projection_error_px=float(residual))
    for frame,img in enumerate(images):
        draw = ImageDraw.Draw(img)
        for idx,color in [(21,'cyan'),(20,'magenta')]:
            x,y=sample[frame,idx]+[0,320*v]
            draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
        if valid[frame]:
            x,y=right[frame]+[0,320*v]
            draw.line((x-5,y,x+5,y),fill='yellow',width=2)
            draw.line((x,y-5,x,y+5),fill='yellow',width=2)
        draw.text((5,320*v+4),name+'   cyan: right   pink: left',fill='white',stroke_width=1,stroke_fill='black')
        draw.text((5,320*v+17),'yellow +: estimated right' if valid[frame] else 'right wrist unavailable',fill='yellow',stroke_width=1,stroke_fill='black')
subprocess.run(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','320x640','-r','5','-i','-',
                '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/'raise-side-audit.mp4')],
               input=b''.join(im.tobytes() for im in images),check=True)
(site/'raise-side-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
