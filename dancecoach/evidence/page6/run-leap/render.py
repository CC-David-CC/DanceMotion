"""Render the verified replay with a fixed camera and a visual ground plane."""
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

folder = Path(__file__).resolve().parent
xml = ET.parse(folder/'model.xml')
world = xml.find('worldbody')
ET.SubElement(world, 'light', pos='4 -3 6', dir='0 0.4 -1')
ET.SubElement(world, 'geom', type='plane', size='15 5 0.01', rgba='.17 .22 .24 1',
              contype='0', conaffinity='0')
for x in range(11):
    ET.SubElement(world, 'geom', type='box', pos=f'{x} 0 .001', size='.012 1.6 .001',
                  rgba='.45 .51 .51 1', contype='0', conaffinity='0')
model = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding='unicode'))
model.vis.global_.offwidth = 960
data = mj.MjData(model)
camera = mj.MjvCamera()
camera.lookat[:] = [4.84, -.37, .85]
camera.azimuth = 90
camera.elevation = -8
camera.distance = 5.7
poses = np.load(folder/'reference.npz')['qpos']
cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x360',
       '-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'replay.mp4')]
with mj.Renderer(model, height=360, width=960) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
    for pose in poses:
        data.qpos[:] = pose
        mj.mj_forward(model,data)
        renderer.update_scene(data,camera=camera)
        encoder.stdin.write(renderer.render().tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('Video encoding failed')
