"""Pack each mesh/Gaussian pair into one frame so both views share a clock."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
from surfaces import render_pair

folder = Path(__file__).resolve().parent
source = folder.parent/'run-leap/actuated/motion.npz'
trial = np.load(source)
parents = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
camera = np.array([[50,0,-200,320],[0,-200,0,420]])
with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'paired.mp4')],stdin=subprocess.PIPE) as proc:
    for pose in trial['positions_y_up']:
        mesh,gaussian = render_pair(pose, parents, camera)
        proc.stdin.write(np.concatenate((mesh,gaussian),axis=1).tobytes())
    proc.stdin.close()
    if proc.wait(): raise RuntimeError('Encoding failed')
(folder/'trial.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),time_s=trial['time_s'].tolist(),loads_N=trial['ground_normal_N_left_right_other'].round(1).tolist(),identity='dancer_001',projection=camera.tolist())))
(folder/'trial-data.js').write_text('const trial = ' + (folder/'trial.json').read_text() + ';\n')
