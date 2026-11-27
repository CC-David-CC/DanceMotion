"""Draw independent wrist predictions and corresponding projected truth on the held-out replay."""
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from benchmark import folder, root, standing

trial = standing/'held-out-raises/raise-right/standing-controller-50hz-d450-world-arms2x'
views = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
frames = subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(trial/'paired.mp4'),
                                  '-f','rawvideo','-pix_fmt','rgb24','-'])
frames = np.frombuffer(frames, np.uint8).reshape(-1,320,640,3)
out = root/'site/6/camera-session/results/wrist-overlay.mp4'
with np.load(folder/'high-coverage-predictions.npz') as estimates:
    assert all(len(frames)==len(estimates[c])==len(views[c]['pixels']) for c in ('front','oblique'))
    command = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x320',
               '-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for i, frame in enumerate(frames):
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            for panel, camera in enumerate(('front','oblique')):
                x,y = views[camera]['pixels'][i][21]
                x += panel*320
                draw.ellipse((x-6,y-6,x+6,y+6),outline='cyan',width=2)
                x,y = estimates[camera][i,3]
                x += panel*320
                draw.line((x-4,y,x+4,y),fill='yellow',width=2)
                draw.line((x,y-4,x,y+4),fill='yellow',width=2)
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Overlay encoding failed')
