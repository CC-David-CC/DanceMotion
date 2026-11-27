"""Render the saved powered heel rise with synchronized body and foot views."""
import argparse
import json
import subprocess

import mujoco as mj
import numpy as np

from check_heel_rise import bank

parser = argparse.ArgumentParser()
parser.add_argument('scale', nargs='?', choices=['0.9','1.1'], default='0.9')
scale = parser.parse_args().scale
folder = bank / 'powered-heel-rise/forefoot-feedback' / scale
report = json.loads((folder/'report.json').read_text())
model = mj.MjModel.from_xml_path(str(bank/report['rig']))
data = mj.MjData(model)
cameras = []
for height, distance in ((.78, 2.7), (.13, .82)):
    cam = mj.MjvCamera()
    cam.lookat[:] = np.array([0, .08, height]) * (float(scale)/.9)
    cam.azimuth, cam.elevation, cam.distance = 20, -8, distance * (float(scale)/.9)
    cameras.append(cam)
with mj.Renderer(model, 360, 400) as renderer, np.load(folder/'rollout.npz') as rollout:
    cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x360',
           '-framerate','25','-i','pipe:0','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'preview.mp4')]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for q in rollout['realized_qpos'][::2]:
            data.qpos[:] = q
            mj.mj_forward(model,data)
            views = []
            for cam in cameras:
                renderer.update_scene(data, camera=cam)
                views.append(renderer.render().copy())
            process.stdin.write(np.concatenate(views,axis=1).tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Video encoding failed")
