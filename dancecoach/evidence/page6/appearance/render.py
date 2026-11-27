"""Orthographic surface mesh and Gaussian preview from one frozen Kimodo pose."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

out = Path(__file__).resolve().parent
source = out.parent/'run-leap'
frame = 35
archive = source/'reference.npz'
pose = np.load(archive)['joint_positions_world'][frame,0]
parents = json.loads((source/'skeleton.json').read_text())['parents']
# World X is travel, Z is up. Both renderers use this affine camera.
camera = np.array([[200.,45.,0.,320.-200*pose[0,0]], [0.,12.,-200.,420.]])
project = lambda pts: pts @ camera[:,:3].T + camera[:,3]
from surfaces import render_pair
mesh, gaussian = render_pair(pose,parents,camera)
mesh.save(out/'mesh.png')
gaussian.save(out/'gaussian.png')
(out/'state.json').write_text(json.dumps(dict(frame=frame,time_s=frame/30,identity='dancer_001',
    projection=camera.tolist(),joint_pixels=project(pose).tolist(),source_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    collision_state='disabled in upstream kinematic replay',appearance='Bone ellipsoid triangle meshes and analytic projected Gaussian ellipsoids'),indent=2)+'\n')
