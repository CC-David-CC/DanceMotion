"""Render the verified native joint replay with a pelvis-following inspection camera."""
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

here=Path(__file__).resolve().parent
folder=here/'scenes/walk_turn_n01/mujoco'
xml=ET.parse(folder/'model.xml')
world=xml.find('worldbody')
ET.SubElement(world,'light',pos='5 -3 8',dir='0 .2 -1')
ET.SubElement(world,'geom',type='plane',size='18 12 .01',rgba='.19 .24 .28 1',contype='0',conaffinity='0')
for i in range(-4,15):
    for x,y,sx,sy in [(i,0,.008,8),(5,i,10,.008)]:
        ET.SubElement(world,'geom',type='box',pos=f'{x} {y} .001',size=f'{sx} {sy} .001',
                      rgba='.43 .49 .49 1',contype='0',conaffinity='0')
model=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'))
model.vis.global_.offwidth=640
data=mj.MjData(model)
camera=mj.MjvCamera()
camera.azimuth=70;camera.elevation=-12;camera.distance=3.5
out=here.parents[2]/'site/6/walk-turn/replay.mp4'
with np.load(folder/'reference.npz') as ref, mj.Renderer(model,height=360,width=640) as renderer, subprocess.Popen([
        'ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','30','-i','-',
        '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE) as encoder:
    for pose,joints in zip(ref['qpos'],ref['joint_positions_world']):
        data.qpos[:]=pose;mj.mj_forward(model,data)
        camera.lookat[:]=[*joints[0,0,:2],.85]
        renderer.update_scene(data,camera=camera)
        encoder.stdin.write(renderer.render().tobytes())
    encoder.stdin.close()
    if encoder.wait():raise RuntimeError('Video encoding failed')
