"""Compare the archived replay skin with the realized collision geometry at its first sample."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'dancecoach/motiongpt'))
from cesium_skin import faces, names, skin, weights
from fit_foot_skin import FootSkin

rig = root / 'data/mujoco_step66/actuated_model.xml'
trial = root / 'dancecoach/motiongpt/standing-set/one-leg-balance/balance-right-2611251202/standing-controller-50hz-d450-arm-gravity-weight-shift'
assert hashlib.sha256(rig.read_bytes()).hexdigest() == json.loads((trial/'report.json').read_text())['rig_sha256']
model = mujoco.MjModel.from_xml_path(str(rig))
data = mujoco.MjData(model)
with np.load(trial/'motion.npz') as motion:
    data.qpos[:] = motion['realized_qpos'][0]
    pose = motion['positions_y_up'][0][:,[0,2,1]] * [1,-1,1]
    time = float(motion['time_s'][0])
mujoco.mj_kinematics(model, data)
floor = data.geom_xpos[model.geom('floor').id,2]
ankle = data.xpos[model.body('body_right_ankle').id]
sections = []
for i in range(6):
    geom = model.geom(f'sole_right_section_{i:02}').id
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
    sections.append(local @ data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom])
surface = weights[:,[names.index(f'leg_joint_R_{i}') for i in (3,5)]].sum(axis=1) > .45
foot_faces = faces[surface[faces].all(axis=1)]
image = Image.new('RGB',(1080,310),'#182128')
draw = ImageDraw.Draw(image)
fits = FootSkin(model).pose(data.qpos)
for col,(label,verts) in enumerate([('Replay skin',skin(pose,1)),('Sole-fitted skin',skin(pose,1,foot_vertices=fits)),('MuJoCo collision sole',None)]):
    def xy(p):
        return (int(col*360+86+(p[1]-ankle[1])*690),int(187-(p[2]-floor)*690))
    draw.text((col*360+12,12),label,fill='white')
    draw.line((col*360,187,(col+1)*360-1,187),fill='white',width=2)
    if verts is None:
        for section in sections:
            hull = ConvexHull(section[:,1:])
            draw.polygon([xy(section[j]) for j in hull.vertices], fill='#56a8a2',outline='white')
        lowest = min(s[:,2].min() for s in sections)
    else:
        for tri in foot_faces:
            draw.polygon([xy(verts[j]) for j in tri],fill='#93abc3')
        lowest = verts[np.unique(foot_faces),2].min()
    x,y = xy(ankle)
    draw.ellipse((x-4,y-4,x+4,y+4),fill='#ffd451')
    draw.text((col*360+12,258),f'Lowest displayed point: {(lowest-floor)*100:+.1f} cm',fill='white')
draw.text((12,285),f'Right foot at {time:.2f} s   |   white line = floor   |   yellow = simulated ankle   |   shared side view and scale',fill='white')
image.save(here/'foot-floor.png')
