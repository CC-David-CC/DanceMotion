#!/usr/bin/env python3
"""Install DanceMotion Step 32 lighting controls on the verified Step 31 sources.

Run from ~/Projects/DanceMotion with --check or --apply. Complete source payloads
are embedded below. Existing data/native scenes are not changed. No dependency
installation, network, rendering, training or privileged operations occur here.
The three replacements are backed up. The inspection export change is wording
only. Source conflict detection is exact. Do not edit concurrently; this is not
a multi-file transaction. Rollback is best-effort and hash-guarded.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASELINE = {'src/body_geometry.py': 'e6daed22fdc1c696c3cf8b3c4c7ce9853815d38ed18f7667e34f5a34ba34b8a4',
 'src/box_stage.py': 'f25ed4668b0bf8bcaac9dde17de08fa09dd19adc2dab9a75f844161e2727b08d',
 'src/camera_geometry.py': '25741bf58797f17d425ae28819b319c13bfef8a71bd8986cb88def8bdf5c999f',
 'src/contact.py': 'df91ce02f8ae1041d8b3b9412d5691091107b0435831dd31c2f946ad562b8fe1',
 'src/encode_releve_sequence.py': '38cdb590d72527fc568ed7fcc2ba50094ea5b1e733bbc504f105f177e0fe55b2',
 'src/first_surface.py': '61aafdafe8dcbda3c900fd6700ffb7e11d77a373ab0123c560470a64b3e4a95c',
 'src/foot_states.py': '5c09c6ad0699f3a9fc2a7e84dd95b969c723e6b60d5234870f2c5cdb55363e45',
 'src/inspection_scene.py': '3e7d3c73852352be5e6819447279a18defd1b170c71d13e8c31710e67caae840',
 'src/kinematics.py': '79be92e3f0080e7178fafc04d4e8864f99c0117138dbb3ac25090f93466551ec',
 'src/make_occlusion_sequence.py': '8503a8ee2bae466200053bd2bc4973ddabdee212f4dae11755a00e5200d2c5de',
 'src/make_pose_scene.py': '5a6cf29964a7e16251b7123ae6c226d54aacb98c85567c22c1760b36de66e508',
 'src/make_releve_sequence.py': '4fe9e39f0dfee1ff8ca2c2e5db443b0c61f871482921b75f165030888c4f327f',
 'src/mesh_rays.py': '50f36b7d28ede2ade976bfce79e7100ad7f6d177cb743699a263f2fa8b6b6b05',
 'src/orthographic_lift.py': '3df558629c66dc851442646da1ec0195cd52b76d530c2ad5dc94c078c87c51ba',
 'src/render_scene.py': 'e7887ba23e5bb3070c36be805b648fb8d5feb91db49041386a01229424c12876',
 'src/run_lifting_baseline.py': '7ef077c03f7b11e9c71018383ec85aab71051b7505c4d08e09b5fb38ee6309c1',
 'src/scene_contract.py': '64340aad14c1c202198ec0832fb30c40ffbe6d48b302e6eaa4baf9a81bea3bcd',
 'src/shoe_geometry.py': '7bdb35f0b74764fc93c92417538c129f668827ea810d98977373a7ecf84eb20f',
 'src/stage_scene.py': 'afe4754c906600cf00eb00d4617886d6c7b9c804bb46f659f7a074d6f4dde7bf',
 'src/surface_geometry.py': 'bbebd57c0d2096125cf89f333459ab877c63ced130c97490686740c1e96378be',
 'src/verify_occlusion_sequence.py': 'fccdc830d27d4479e55ffe5711566820f1b0a39efb4034ad4abb1f9c99f98316',
 'src/verify_releve_sequence.py': 'e4f9f0c29e7b76380bcbb74698e5bb48cfa83ccd4506b4b65d86070c83dd6fcc',
 'src/verify_scene_observations.py': 'f498e839634bc906fbcff80e0480c82ffc3bc2a124a734dac7424d4096a9e7d6',
 'tests/test_anatomical_axes.py': 'aab243b3eb0d5872bc4b58d0fb5ee8f66fd92e8da263e3abc30317301323ea67',
 'tests/test_body_geometry.py': '5c3ea0d39760250bb87755bd79c570b078ee8d2c45205efb5603566091ad9174',
 'tests/test_box_stage.py': 'a1e1b5e049e9966b197bc3fe34017d2e82531f75d033de1349b3c3667b2b5080',
 'tests/test_contact.py': '7161b17387196db74f639ade360cecb0e3da8031fb8de8a77888eeae0a484a9d',
 'tests/test_feet.py': '3f5cd58411a5934da67d51f68f0e927fc7bfb78603855a6889f024272b642915',
 'tests/test_first_surface.py': '3a0a0e2883dc7bf4fe943adf9d1837f2509bbf79c2b40bb19d983c0e721c4cd7',
 'tests/test_foot_states.py': 'c97ea3aacd8ace058263c30b93db09510eebb986cbfa19228708b91b740b8bff',
 'tests/test_handstand.py': '173045294a1eda2b13a738ac2eb9e7a98d7e4bcf4282c330d75e7529b8535dfd',
 'tests/test_inspection_scene.py': '770e017bf6b8ac13c88194aff067911062ec2e7d783099527de8e7dfd2b37d1a',
 'tests/test_inversion.py': 'c3041c274df18cefadb887f07c59c93cf10e127a469950a36c77e3ca62324dd8',
 'tests/test_kinematics.py': 'f4cb92a2863d593f82065c6b745a3eb2ae0014b8ff6d7b71fe64003fbefca768',
 'tests/test_lifting_baseline.py': '173e1384a2a98e74f26535ab46b67d4676acc4513226bc6855689de3674822e4',
 'tests/test_mesh_rays.py': 'e66bd05d5449cf98dd8be0375d5f2ec7b07b54c7d99a3c1617a5ebbc4834ef1c',
 'tests/test_occlusion_observations.py': 'f40782e9330382892505180bfa3ccc4c7308f03eb93699600d999ebe0878e2b9',
 'tests/test_occlusion_sequence.py': '8ccf79d225accc0dac7aa8ec7b572c0ac98daa6a5af13787f0fcb3c63c31334d',
 'tests/test_orthographic_lift.py': '71126d524a7d4f52fa8aec6a14f1fa1958d7208e2b0ba11156ed6fea57a2f2ac',
 'tests/test_releve_observations.py': '9d4ae129329f2514e73d71adba9315d5c86f963f9a4cb3a62a9121acf1f9cd43',
 'tests/test_releve_sequence.py': '4d5f63d7f340de7db71a3c79a9f9ec9e68097b9be330ebd419bcb443142e0550',
 'tests/test_scene_contract.py': '9f6efe959d1ac5d99877766bb8904668c2763b675dbcfe8a81d4687659382ea3',
 'tests/test_scene_projection.py': 'c94dc3c97603c11aa37e3c7c2a2da30cc139e86cbe19330687238bfcb25d48a0',
 'tests/test_shoe_geometry.py': '235c5a552f3849e99e095b9614e4fab92eb015515550c4460713d8d57ce76799',
 'tests/test_shoe_surface.py': 'a301699701bb6c2df3b3c7a72fe40ce473efe457ffa2795b1cbc65ace4874cf1',
 'tests/test_shoe_views.py': '2ec51dd94da63bd9712367ff7cafbe92d9c80e1ab81e01d382d59d1198f3bd98',
 'tests/test_surface_geometry.py': 'f57680d4f606288063146fcc6d827c8e96c6351ef9e3db71cb655f876a7bcc02'}

PAYLOAD = {'docs/step32_lighting.md': '# DanceMotion Step 32 — repeatable ceiling lighting\n'
                            '\n'
                            '## Result motivating this step\n'
                            '\n'
                            "The operator's single-small-light diagnostic shows clear dancer-shaped floor\n"
                            'shadows. The original four lights all reported shadow casting enabled. This\n'
                            'rules out a scene-wide inability to cast shadows in the tested scene. It does\n'
                            'not uniquely explain the original weak shadows: the diagnostic changed light\n'
                            'count, emitter size, World strength and explicitly selected scene lighting.\n'
                            'The grain in the screenshot has not been diagnosed or certified as resolved.\n'
                            '\n'
                            'This step adds reproducible lighting controls and a three-still comparison.\n'
                            'No training, observer evaluation, animation rebuild or perspective-label '
                            'export.\n'
                            '\n'
                            '## One representation and one adapter\n'
                            '\n'
                            '`stage.lighting` remains the existing explicit structure: engine, white '
                            'ceiling\n'
                            'area-light profile, World strength, common radiant power, common emitter size,\n'
                            'and the list of participating ceiling positions. Presets only construct that\n'
                            'data. There are no per-preset rendering branches and no second actor model.\n'
                            '\n'
                            'The original `neutral` specification is unchanged. The fixed room, inspector\n'
                            'start and recording-camera rig are still validated against the same fixture.\n'
                            'Lighting validation is now separate: one through four distinct original '
                            'ceiling\n'
                            'positions, common power 0–10000 W, size 0.05–4 m and World strength 0–1. '
                            'Lights\n'
                            'remain white, disk-shaped and downward-facing, with normalization and shadows\n'
                            'on. This is deliberately a bounded ceiling-light system, not arbitrary '
                            'lighting.\n'
                            'Radiant watts in Blender are not the electrical rating of a household bulb.\n'
                            '\n'
                            '| Preset | Lights | Size per emitter | Power per emitter | World strength |\n'
                            '|---|---:|---:|---:|---:|\n'
                            '| neutral | Four original ceiling positions | 4 m | 1000 W | 0.08 |\n'
                            '| single_soft | Original position (4, 2.5, 3.8) m | 4 m | 1000 W | 0 |\n'
                            '| single_small | Same single position | 0.25 m | 1000 W | 0 |\n'
                            '\n'
                            'Only emitter size differs between the two single-light presets. Normalize=True\n'
                            'keeps total emitter power fixed while size changes. Comparing `neutral` to '
                            'either\n'
                            'single-light setting also changes total power and World strength; that is not '
                            'a\n'
                            'single-variable experiment or an equal-brightness comparison.\n'
                            '\n'
                            '`stage_scene.apply_lighting` and `verify_lighting` serve both the room builder '
                            'and\n'
                            'the study. They do not edit body geometry, cameras, materials or animation.\n'
                            '`box_stage.py --lighting ...` makes the settings available to future ordinary\n'
                            'scene generation. `inspection_scene.py` only receives wording updates so its\n'
                            'README and limitations do not incorrectly claim all exports use neutral '
                            'lighting.\n'
                            '\n'
                            '## Install and render only three stills\n'
                            '\n'
                            'Save `dancemotion_step32_lighting.py` to `~/Downloads/`.\n'
                            '\n'
                            '```bash\n'
                            "bash -euo pipefail <<'SH'\n"
                            'cd ~/Projects/DanceMotion\n'
                            'python3 ~/Downloads/dancemotion_step32_lighting.py --apply\n'
                            'blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \\\n'
                            '  --python src/lighting_study.py -- \\\n'
                            '  --report data/box_stage_10_inspection_report.json \\\n'
                            '  --camera room_NE --frame 37 --output-name lighting_step32 \\\n'
                            '  2>&1 | tee data/lighting_step32.log\n'
                            'SH\n'
                            '```\n'
                            '\n'
                            'The study loads the existing verified native room scene. Both the source JSON\n'
                            'and native scene must match their inspection-report hashes. A saved manual\n'
                            'change will stop the study; it will not silently use altered geometry/cameras.\n'
                            'All three images use room_NE, frame 37, 1280x720 pixels and the same color '
                            'settings.\n'
                            "This is a fixed recording-camera view, not the movable inspector's screenshot.\n"
                            'The preset lighting is applied, the still is rendered, and evaluated mesh and\n'
                            'camera snapshots are checked before and after each render. Render sampling is\n'
                            '128 samples, four shadow rays, eight shadow steps for all three images. The\n'
                            'actual light jitter settings are recorded. These settings are not a promise of\n'
                            'noise-free shadows or physical photometric accuracy.\n'
                            '\n'
                            'There is no animation baking or saving of the `.blend`. The original source,\n'
                            'scene and previous reports are never overwritten. The new image and report\n'
                            'folders must be unused. A failed run can leave partial outputs; retain the log\n'
                            'and use a new output name for an intentional retry. No concurrent writers.\n'
                            '\n'
                            'Expected progress and completion:\n'
                            '\n'
                            '```text\n'
                            'LIGHTING_STUDY_LOAD_VERIFIED_SCENE\n'
                            'LIGHTING_STUDY_RENDER 1/3 neutral frame=37\n'
                            'LIGHTING_STUDY_IMAGE_SAVED neutral 1280x720\n'
                            '...\n'
                            'LIGHTING_STUDY_RENDERED\n'
                            '```\n'
                            '\n'
                            'The marker means the images were written and the declared integrity checks\n'
                            'passed. It does not mean image-quality or shadow-quality acceptance.\n'
                            '\n'
                            '## Outputs and operator action\n'
                            '\n'
                            '```text\n'
                            'renders/lighting_step32/neutral.png\n'
                            'renders/lighting_step32/single_soft.png\n'
                            'renders/lighting_step32/single_small.png\n'
                            'data/lighting_step32/report.json\n'
                            'data/lighting_step32/neutral.json\n'
                            'data/lighting_step32/single_soft.json\n'
                            'data/lighting_step32/single_small.json\n'
                            '```\n'
                            '\n'
                            'Each new JSON is a complete canonical source copy differing only in lighting;\n'
                            'these are reproducible scene inputs, not observer targets or a sufficient '
                            'dataset.\n'
                            'They can later be exported through the ordinary inspection path with fresh '
                            'names.\n'
                            '\n'
                            '```bash\n'
                            'xdg-open renders/lighting_step32/neutral.png\n'
                            'xdg-open renders/lighting_step32/single_soft.png\n'
                            'xdg-open renders/lighting_step32/single_small.png\n'
                            '```\n'
                            '\n'
                            'Return the three PNGs, `data/lighting_step32/report.json`, and terminal '
                            'output.\n'
                            'On failure, return `data/lighting_step32.log`; do not change tolerances to '
                            'force a pass.\n'
                            'Look for shadow softness and contrast, actor readability, floor contact cues '
                            'and\n'
                            'remaining speckling. Do not judge physical contact or dynamics from shadows '
                            'alone.\n'
                            '\n'
                            '## Changed files\n'
                            '\n'
                            'Guarded backups and replacements: `src/box_stage.py`, `src/stage_scene.py`,\n'
                            '`src/inspection_scene.py` (wording only in the inspection exporter).\n'
                            'Additions: `src/stage_lighting.py`, `src/lighting_study.py`,\n'
                            '`tests/test_stage_lighting.py`, `docs/step32_lighting.md`.\n'
                            'No dependencies, package installation, GPU selection, network or training.\n'
                            'The updater checks captured source hashes, stages tests, preserves old files,\n'
                            'and uses best-effort hash-guarded rollback. It is not a multi-file '
                            'transaction.\n'
                            '\n'
                            '## Evidence boundaries\n'
                            '\n'
                            'Pure tests check the original default, finite/range constraints, invalid '
                            'input,\n'
                            'source invariance across counts/phase modes/presets, changed-camera rejection,\n'
                            'provenance mismatch refusal, output-path constraints and PNG header checks.\n'
                            'The old stage tests are unchanged. No native Blender execution is available in\n'
                            'the assistant workspace for this update; the operator run is the native check.\n'
                            'PNG header/hash checks do not decode or judge lighting. The study checks only\n'
                            'frame 37 by default, not shadow stability during animation. Recorded source\n'
                            'parameters are repeatable; GPU pixels need not be bit-identical across '
                            'hardware.\n'
                            'The old orthographic exporter continues to reject room scenes. Full '
                            'perspective\n'
                            'capture, room-aware labels, new choreography, appearance variation, other '
                            'light\n'
                            'types and model selection remain outside this step.\n'
                            '\n'
                            '## Primary references\n'
                            '\n'
                            '- Blender 5.0 Light Objects: '
                            'https://docs.blender.org/manual/en/5.0/render/lights/light_object.html\n'
                            '- Blender 5.0 EEVEE sampling: '
                            'https://docs.blender.org/manual/en/5.0/render/eevee/render_settings/sampling.html\n'
                            '- Blender 5.0 World API: https://docs.blender.org/api/5.0/bpy.types.World.html\n'
                            '- Blender 5.0 Light API: '
                            'https://docs.blender.org/api/5.0/bpy.types.Light.html\n',
 'src/box_stage.py': '"""One explicit box-room profile and the existing anchored motion, for 1--10 people.\n'
                     '\n'
                     'This module has no Blender or learning dependency. Frames remain authoritative.\n'
                     'The named room/camera profile is intentionally bounded, not a general camera API.\n'
                     'A new profile requires new validation rather than silently refitting the cameras.\n'
                     '"""\n'
                     'from __future__ import annotations\n'
                     'import argparse\n'
                     'import copy\n'
                     'import hashlib\n'
                     'import itertools\n'
                     'import json\n'
                     'import math\n'
                     'import os\n'
                     'from pathlib import Path\n'
                     'import tempfile\n'
                     '\n'
                     'from stage_lighting import PRESETS, lighting_spec, validate_lighting\n'
                     'from kinematics import make_dancer\n'
                     'from make_releve_sequence import build_clip as build_releve, material_anchor_indices\n'
                     'from scene_contract import require_name, validate_scene\n'
                     'from surface_geometry import body_capsules, evaluate_surface\n'
                     '\n'
                     'ROOT = Path(__file__).resolve().parents[1]\n'
                     "PROFILE = 'dancemotion.box_stage.v1'\n"
                     'SLOTS = ((0.,-1.2),(0.,1.2),(-2.,-1.2),(-2.,1.2),(2.,-1.2),(2.,1.2),\n'
                     '         (-4.,-1.2),(-4.,1.2),(4.,-1.2),(4.,1.2))\n'
                     'TOL = 1e-8\n'
                     '\n'
                     '\n'
                     'def require(ok, message):\n'
                     '    if not ok:\n'
                     '        raise ValueError(message)\n'
                     '\n'
                     '\n'
                     'def digest(value):\n'
                     "    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),\n"
                     '                                     allow_nan=False).encode()).hexdigest()\n'
                     '\n'
                     '\n'
                     "def stage_spec(lighting='neutral'):\n"
                     '    """Fresh values; no actor count or actor bounds enter this specification."""\n'
                     '    cameras = []\n'
                     "    for name, x, y in (('room_NE',7.4,5.4),('room_NW',-7.4,5.4),\n"
                     "                       ('room_SW',-7.4,-5.4),('room_SE',7.4,-5.4)):\n"
                     "        cameras.append({'id':name, 'location_m':[x,y,3.4], 'target_m':[0.,0.,1.0]})\n"
                     '    return {\n'
                     "        'schema':PROFILE,\n"
                     "        'room':{'interior_m':[16.,12.,4.], 'wall_thickness_m':0.12,\n"
                     "                'floor_top_z_m':0., 'ceiling':True},\n"
                     "        'capture_rig':{'profile':'fixed_ideal_pinhole_corners.v1',\n"
                     "            'resolution':[1280,720], 'lens_mm':20., 'sensor_width_mm':36.,\n"
                     "            'sensor_height_mm':20.25, 'sensor_fit':'HORIZONTAL',\n"
                     "            'shift':[0.,0.], 'pixel_aspect':[1.,1.], 'clip_m':[0.05,100.],\n"
                     "            'cameras':cameras},\n"
                     "        'inspection_start':{'location_m':[7.1,5.1,3.25], 'target_m':[0.,0.,1.0],\n"
                     "                            'lens_mm':20.},\n"
                     "        'lighting':lighting_spec(lighting),\n"
                     '    }\n'
                     '\n'
                     '\n'
                     'def validate_stage(spec):\n'
                     '    # The room, recording rig and inspector start remain the fixed fixture.\n'
                     '    # Lighting is an independent, explicitly validated input, not a camera mode.\n'
                     "    require(isinstance(spec, dict), 'stage must be an object')\n"
                     "    fixed = {k:v for k,v in spec.items() if k != 'lighting'}\n"
                     "    expected = {k:v for k,v in stage_spec().items() if k != 'lighting'}\n"
                     '    require(digest(fixed) == digest(expected),\n'
                     "            'Unsupported or modified box-stage profile; do not silently refit "
                     "cameras')\n"
                     "    validate_lighting(spec.get('lighting'))\n"
                     '    return spec\n'
                     '\n'
                     '\n'
                     'def motion_spec(count, choreography):\n'
                     "    require(type(count) is int and 1 <= count <= 10, 'Dancer count must be an integer "
                     "from 1 through 10')\n"
                     "    require(choreography in ('unison','staggered'), 'Choreography must be unison or "
                     "staggered')\n"
                     "    return {'model':'existing_anchored_releve_room_layout.v1',\n"
                     "            'choreography':choreography,\n"
                     "            'provenance':'Existing procedural Step 27 motion; no human recordings or "
                     "pose weights',\n"
                     "            'instances':[{'id':f'dancer_{i+1:03d}', 'slot_xy_m':list(SLOTS[i]),\n"
                     "                          'template_index':0 if choreography == 'unison' else i%3}\n"
                     '                         for i in range(count)]}\n'
                     '\n'
                     '\n'
                     "def build_clip(count=10, choreography='staggered', lighting='neutral'):\n"
                     '    motion = motion_spec(count, choreography)\n'
                     '    base = build_releve()\n'
                     "    first = base['frames'][0]['people']\n"
                     '    frames = []\n'
                     "    for frame in base['frames']:\n"
                     '        people = []\n'
                     "        for inst in motion['instances']:\n"
                     "            index = inst['template_index']\n"
                     "            person = copy.deepcopy(frame['people'][index])\n"
                     "            person['id'] = inst['id']\n"
                     "            person['root_position'][0] += inst['slot_xy_m'][0] - "
                     "first[index]['root_position'][0]\n"
                     "            person['root_position'][1] += inst['slot_xy_m'][1]\n"
                     '            people.append(person)\n'
                     "        frames.append({'frame':frame['frame'], 'people':people})\n"
                     "    return {'schema':'dancemotion.scene.v1','fps':base['fps'], "
                     "'stage':stage_spec(lighting),\n"
                     "            'motion':motion, 'frames':frames}\n"
                     '\n'
                     '\n'
                     'def cross(a,b):\n'
                     '    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])\n'
                     '\n'
                     '\n'
                     'def unit(a):\n'
                     '    d = math.hypot(*a)\n'
                     "    require(d > 1e-12, 'Degenerate camera basis')\n"
                     '    return tuple(x/d for x in a)\n'
                     '\n'
                     '\n'
                     'def camera_matrix(camera):\n'
                     "    o = camera['location_m']\n"
                     "    forward = unit(tuple(t-x for t,x in zip(camera['target_m'],o)))\n"
                     '    right = unit(cross(forward,(0.,0.,1.)))\n'
                     '    up = cross(right,forward)\n'
                     '    return [[right[d],up[d],-forward[d],o[d]] for d in range(3)] + [[0.,0.,0.,1.]]\n'
                     '\n'
                     '\n'
                     'def project(point, camera, rig):\n'
                     '    """Ideal pinhole, horizontal sensor fit, square pixels, top-left coordinates.\n'
                     '\n'
                     '    Only the declared zero-shift profile is supported. No lens distortion,\n'
                     '    antialiasing, visibility, or camera calibration estimation is implied.\n'
                     '    """\n'
                     '    matrix = camera_matrix(camera)\n'
                     '    delta = [point[d]-matrix[d][3] for d in range(3)]\n'
                     '    x,y,z = [sum(matrix[d][axis]*delta[d] for d in range(3)) for axis in range(3)]\n'
                     '    depth = -z\n'
                     "    require(depth > 0, 'Point behind camera')\n"
                     "    w,h = rig['resolution']\n"
                     "    f = w*rig['lens_mm']/rig['sensor_width_mm']\n"
                     '    return (w/2 + f*x/depth, h/2 - f*y/depth, depth)\n'
                     '\n'
                     '\n'
                     'def surface_box(positions, surface, capsules):\n'
                     '    points = []\n'
                     '    for c in capsules:\n'
                     '        for joint in {c.start,c.end}:\n'
                     '            p = positions[joint]\n'
                     '            points.extend(tuple(p[d]+sign*c.radius for d in range(3)) for sign in '
                     '(-1,1))\n'
                     "    for shoe in surface['shoes'].values():\n"
                     "        points.extend(shoe['vertices'])\n"
                     '    return ([min(p[d] for p in points) for d in range(3)],\n'
                     '            [max(p[d] for p in points) for d in range(3)])\n'
                     '\n'
                     '\n'
                     'def box_corners(bounds):\n'
                     '    return itertools.product(*zip(*bounds))\n'
                     '\n'
                     '\n'
                     'def analyze_clip(clip):\n'
                     '    """Integrity checks for this bounded fixture, not learned-model evaluation."""\n'
                     '    validate_scene(clip)\n'
                     "    validate_stage(clip.get('stage'))\n"
                     "    count = len(clip['frames'][0]['people'])\n"
                     "    choreography = clip.get('motion',{}).get('choreography')\n"
                     '    expected = build_clip(count,choreography)\n'
                     "    require(clip['motion'] == expected['motion'], 'Motion instance metadata changed')\n"
                     "    require(clip['fps'] == 24 and len(clip['frames']) == 96, 'Expected 96 samples at "
                     "24 fps')\n"
                     '    rig = make_dancer(); capsules = body_capsules(rig)\n'
                     "    camera_spec = clip['stage']['capture_rig']\n"
                     '    anchors = {}\n'
                     '    minimum_floor = math.inf; drift = 0.; pair_gap = math.inf; wall_gap = math.inf\n'
                     "    margins = {c['id']:math.inf for c in camera_spec['cameras']}\n"
                     '    depth_range = [math.inf,-math.inf]\n'
                     '    comparisons = states = 0\n'
                     "    for frame, ref in zip(clip['frames'],expected['frames']):\n"
                     "        require(frame['frame'] == ref['frame'], 'Changed source sample number')\n"
                     "        actual = {p['id']:p for p in frame['people']}\n"
                     "        reference = {p['id']:p for p in ref['people']}\n"
                     "        require(set(actual) == set(reference), 'Actor identity/count changed across "
                     "samples')\n"
                     '        boxes = []\n'
                     '        for pid, p in actual.items():\n'
                     '            target = reference[pid]\n'
                     "            require(math.dist(p['root_position'],target['root_position']) < TOL, "
                     "'Changed prescribed root')\n"
                     "            require(set(p['local_rotations']) == set(target['local_rotations']), "
                     "'Changed motion joints')\n"
                     "            for name, q in p['local_rotations'].items():\n"
                     "                expected_q = target['local_rotations'][name]\n"
                     '                require(min(math.dist(q,expected_q),math.dist(q,[-x for x in '
                     'expected_q])) < TOL,\n'
                     "                        'Changed prescribed joint rotation')\n"
                     "            require(p.get('intent_label') == target.get('intent_label'), 'Changed "
                     "intent label')\n"
                     '            positions, rotations = '
                     "rig.forward(p['local_rotations'],p['root_position'])\n"
                     '            surface = evaluate_surface(positions,rotations,capsules)\n'
                     "            minimum_floor = min(minimum_floor,surface['minimum_clearance'])\n"
                     "            require(surface['minimum_clearance'] >= -TOL,'Surface penetrates the "
                     "floor')\n"
                     "            for side in ('left','right'):\n"
                     '                for name, index in material_anchor_indices().items():\n'
                     '                    key=(pid,side,name); '
                     "point=surface['shoes'][side]['vertices'][index]\n"
                     '                    if key not in anchors: anchors[key]=point\n'
                     '                    drift=max(drift,math.dist(point,anchors[key]))\n'
                     '            bounds = surface_box(positions,surface,capsules); boxes.append(bounds)\n'
                     '            lo,hi=bounds\n'
                     '            wall_gap=min(wall_gap,lo[0]+8,8-hi[0],lo[1]+6,6-hi[1],4-hi[2])\n'
                     "            for cam in camera_spec['cameras']:\n"
                     '                for point in box_corners(bounds):\n'
                     '                    u,v,depth=project(point,cam,camera_spec); '
                     "w,h=camera_spec['resolution']\n"
                     '                    margin=min(u/w,1-u/w,v/h,1-v/h)\n'
                     "                    margins[cam['id']]=min(margins[cam['id']],margin)\n"
                     "                    require(camera_spec['clip_m'][0] < depth < "
                     "camera_spec['clip_m'][1], 'Camera clipping')\n"
                     '                    depth_range=[min(depth_range[0],depth),max(depth_range[1],depth)]\n'
                     '                    comparisons += 1\n'
                     '            states += 1\n'
                     '        for a,b in itertools.combinations(boxes,2):\n'
                     '            gap=max(max(a[0][d]-b[1][d],b[0][d]-a[1][d]) for d in range(3))\n'
                     '            pair_gap=min(pair_gap,gap)\n'
                     "            require(gap >= 0.2,'Conservative actor boxes overlap or have inadequate "
                     "separation')\n"
                     "    require(wall_gap > 0.2,'Actor geometry is too close to a wall or ceiling')\n"
                     "    require(drift < TOL,'Planted material anchors moved')\n"
                     "    require(min(margins.values()) > 0.05,'Fixed room cameras do not frame the dancers "
                     "with 5% margin')\n"
                     '    return '
                     "{'status':'BOX_STAGE_SOURCE_VERIFIED','person_count':count,'source_samples':96,\n"
                     "            'person_states_checked':states,'choreography':choreography,\n"
                     "            'stage_sha256':digest(clip['stage']), "
                     "'capture_rig_sha256':digest(camera_spec),\n"
                     "            'lighting_sha256':digest(clip['stage']['lighting']),\n"
                     "            'minimum_active_surface_clearance_m':minimum_floor,\n"
                     "            'maximum_material_anchor_drift_m':drift,\n"
                     "            'minimum_actor_box_gap_m':None if count==1 else pair_gap,\n"
                     "            'minimum_wall_ceiling_gap_m':wall_gap,\n"
                     "            'minimum_normalized_camera_margin':margins, "
                     "'camera_depth_range_m':depth_range,\n"
                     "            'projected_box_corner_checks':comparisons,\n"
                     "            'limitations':['Only the inherited anchored releve motion, no locomotion "
                     "or new choreography',\n"
                     "                'Camera containment is not visibility; dancers may obstruct one "
                     "another',\n"
                     "                'No dynamics, balance, self-collision or learned-observer "
                     "assessment',\n"
                     "                'Native room, cameras, playback and GUI remain separate checks']}\n"
                     '\n'
                     '\n'
                     'def output_path(relative):\n'
                     '    p=ROOT/relative\n'
                     '    for x in (p,*p.parents):\n'
                     '        if x==ROOT: break\n'
                     "        require(not x.is_symlink(),f'Refusing symlink output: {x}')\n"
                     '    p.resolve().relative_to(ROOT)\n'
                     '    return p\n'
                     '\n'
                     '\n'
                     'def publish_json(path,value):\n'
                     '    """Create-only publication: a different run is never overwritten."""\n'
                     '    path.parent.mkdir(parents=True,exist_ok=True)\n'
                     "    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)\n"
                     '    try:\n'
                     "        with os.fdopen(fd,'w') as f:\n"
                     '            '
                     "json.dump(value,f,indent=2,allow_nan=False);f.write('\\n');f.flush();os.fsync(f.fileno())\n"
                     '        os.link(tmp,path)\n'
                     '    finally:\n'
                     '        Path(tmp).unlink(missing_ok=True)\n'
                     '\n'
                     '\n'
                     'def main():\n'
                     '    parser=argparse.ArgumentParser(description=__doc__)\n'
                     "    parser.add_argument('--people',type=int,default=10)\n"
                     '    '
                     "parser.add_argument('--choreography',choices=('unison','staggered'),default='staggered')\n"
                     "    parser.add_argument('--output-name',default='box_stage_10')\n"
                     "    parser.add_argument('--lighting', choices=PRESETS, default='neutral')\n"
                     "    args=parser.parse_args(); name=require_name(args.output_name,'Output name')\n"
                     "    clip_path=output_path(Path('data')/(name+'.json'))\n"
                     "    report_path=output_path(Path('data')/(name+'_math_report.json'))\n"
                     "    require(not clip_path.exists() and not report_path.exists(),'Output exists; use "
                     "another --output-name')\n"
                     '    '
                     'clip=build_clip(args.people,args.choreography,args.lighting);report=analyze_clip(clip)\n'
                     '    publish_json(clip_path,clip)\n'
                     "    report['source_sha256']=hashlib.sha256(clip_path.read_bytes()).hexdigest()\n"
                     '    publish_json(report_path,report)\n'
                     "    print('BOX_STAGE_SOURCE_VERIFIED',flush=True)\n"
                     "    print(f'People: {args.people} | Samples: 96 | Choreography: {args.choreography}')\n"
                     "    print('Lighting:',args.lighting, '| Lighting "
                     "SHA256:',digest(clip['stage']['lighting']))\n"
                     "    print('Fixed capture-rig SHA256:',report['capture_rig_sha256'])\n"
                     "    print('Minimum framing margins:',report['minimum_normalized_camera_margin'])\n"
                     "    print('Source:',clip_path);print('Math report:',report_path)\n"
                     "    print('No rendering, native playback or model training performed.')\n"
                     '\n'
                     "if __name__=='__main__': main()\n",
 'src/inspection_scene.py': '"""Bake a disposable, native Blender inspection scene from canonical samples.\n'
                            '\n'
                            'Run with Blender --python-exit-code 1 --python src/inspection_scene.py -- ...\n'
                            'No rendering, ray queries, training, add-ons, handlers or embedded Python are '
                            'used.\n'
                            'The original JSON is authoritative. The .blend is a derived visual inspection\n'
                            'export, NOT a new simulation state or a source of training labels.\n'
                            '"""\n'
                            'from __future__ import annotations\n'
                            '\n'
                            'import argparse\n'
                            'import hashlib\n'
                            'import json\n'
                            'import math\n'
                            'from pathlib import Path\n'
                            'import sys\n'
                            'import time\n'
                            '\n'
                            'ROOT = Path(__file__).resolve().parents[1]\n'
                            'if str(ROOT / "src") not in sys.path:\n'
                            '    sys.path.insert(0, str(ROOT / "src"))\n'
                            '\n'
                            'from kinematics import make_dancer\n'
                            'from scene_contract import finite_vector, require_name, select_frames\n'
                            'from surface_geometry import body_capsules, evaluate_surface\n'
                            '\n'
                            'SCHEMA = "dancemotion.inspection_scene.v1"\n'
                            'INSPECTOR = "inspection_camera"\n'
                            'GEOMETRY_TOLERANCE_M = 1e-6\n'
                            '\n'
                            '\n'
                            'def plan_scene(clip: dict) -> dict:\n'
                            '    """Plan only existing, explicit samples; never invent a motion or actor '
                            'ID."""\n'
                            '    frames = select_frames(clip)\n'
                            '    ids = sorted({p["id"] for f in frames for p in f["people"]})\n'
                            '    if any(f"shoe_{pid}" == INSPECTOR for pid in ids):\n'
                            '        raise ValueError("Actor ID conflicts with the inspection camera name")\n'
                            '    camera_names = ["front", "diagonal", "feet", *(f"shoe_{pid}" for pid in '
                            'ids)]\n'
                            '    if "stage" in clip:\n'
                            '        from box_stage import validate_stage\n'
                            '        stage = validate_stage(clip["stage"])\n'
                            '        camera_names = [c["id"] for c in stage["capture_rig"]["cameras"]]\n'
                            '    return {\n'
                            '        "ids": ids, "frames": [f["frame"] for f in frames], "fps": '
                            'clip["fps"],\n'
                            '        "person_states": sum(len(f["people"]) for f in frames),\n'
                            '        "camera_names": camera_names,\n'
                            '        "presence": {pid: [f["frame"] for f in frames\n'
                            '                           if any(p["id"] == pid for p in f["people"])] for pid '
                            'in ids},\n'
                            '    }\n'
                            '\n'
                            '\n'
                            'def pose_state(rig, capsules, person):\n'
                            '    positions, orientations = rig.forward(person["local_rotations"], '
                            'person["root_position"])\n'
                            '    surface = evaluate_surface(positions, orientations, capsules)\n'
                            '    if surface["minimum_clearance"] < -1e-7:\n'
                            '        raise ValueError(f"Ground penetration: {person[\'id\']}")\n'
                            '    return positions, surface\n'
                            '\n'
                            '\n'
                            'def validate_reference(reference: dict, source_sha: str, plan: dict) -> dict:\n'
                            '    """The optional camera reference must belong to this exact canonical '
                            'clip."""\n'
                            '    if reference.get("schema") != "dancemotion.observation.v2":\n'
                            '        raise ValueError("Expected the existing observation.v2 reference")\n'
                            '    if reference.get("source_sha256") != source_sha:\n'
                            '        raise ValueError("Reference observations belong to a different source '
                            'file")\n'
                            '    cameras = reference.get("cameras")\n'
                            '    if not isinstance(cameras, dict) or set(cameras) != '
                            'set(plan["camera_names"]):\n'
                            '        raise ValueError("Reference camera set does not match the source '
                            'actors")\n'
                            '    return cameras\n'
                            '\n'
                            '\n'
                            'def flat_points(points):\n'
                            '    return [float(v) for point in points for v in point]\n'
                            '\n'
                            '\n'
                            'def signature(cam, size):\n'
                            '    """All camera settings relevant to the current fixed orthographic '
                            'fixture."""\n'
                            '    return {\n'
                            '        "resolution": list(size), "matrix_world": [list(row) for row in '
                            'cam.matrix_world],\n'
                            '        "type": cam.data.type, "ortho_scale": cam.data.ortho_scale,\n'
                            '        "lens": cam.data.lens, "sensor_fit": cam.data.sensor_fit,\n'
                            '        "sensor_width": cam.data.sensor_width, "sensor_height": '
                            'cam.data.sensor_height,\n'
                            '        "shift": [cam.data.shift_x, cam.data.shift_y],\n'
                            '        "clip": [cam.data.clip_start, cam.data.clip_end],\n'
                            '    }\n'
                            '\n'
                            '\n'
                            'def compare_camera_reference(actual, reference):\n'
                            '    worst = 0.0\n'
                            '    if set(actual) != set(reference):\n'
                            '        raise ValueError("Camera set differs from the recorded reference")\n'
                            '    for name, sig in actual.items():\n'
                            '        expected = reference[name]\n'
                            '        matrix = expected.get("matrix_world")\n'
                            '        if not isinstance(matrix, (list, tuple)) or len(matrix) != 4:\n'
                            '            raise ValueError(f"{name}: reference matrix must be 4 x 4")\n'
                            '        for row in matrix:\n'
                            '            finite_vector(row, 4, f"{name}.matrix_world row")\n'
                            '        scale = expected.get("ortho_scale")\n'
                            '        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or '
                            'not math.isfinite(scale) or scale <= 0:\n'
                            '            raise ValueError(f"{name}: invalid orthographic scale")\n'
                            '        if expected.get("projection") != "orthographic" or sig["type"] != '
                            '"ORTHO":\n'
                            '            raise ValueError(f"{name}: this reference comparison is '
                            'orthographic only")\n'
                            '        for key in ("resolution", "sensor_fit", "shift"):\n'
                            '            if sig[key] != expected.get(key):\n'
                            '                raise ValueError(f"{name}: changed {key}")\n'
                            '        if expected.get("pixel_aspect") != [1.0, 1.0] or '
                            'expected.get("resolution_percentage") != 100:\n'
                            '            raise ValueError(f"{name}: unsupported reference pixel '
                            'convention")\n'
                            '        error = max(abs(sig["ortho_scale"] - expected["ortho_scale"]),\n'
                            '                    max(abs(a-b) for ra, rb in zip(sig["matrix_world"], '
                            'expected["matrix_world"])\n'
                            '                        for a, b in zip(ra, rb)))\n'
                            '        if not math.isfinite(error) or error > 1e-6:\n'
                            '            raise ValueError(f"{name}: camera differs from reference by '
                            '{error}")\n'
                            '        worst = max(worst, error)\n'
                            '    return worst\n'
                            '\n'
                            '\n'
                            'def freeze_transform(obj):\n'
                            '    # Accidental-edit protection, not an authorization/security boundary.\n'
                            '    obj.lock_location = (True,) * 3\n'
                            '    obj.lock_rotation = (True,) * 3\n'
                            '    obj.lock_scale = (True,) * 3\n'
                            '    obj.hide_select = True\n'
                            '\n'
                            '\n'
                            'def actor_objects(parts):\n'
                            '    return [obj for group in parts.values() for obj in group if obj is not '
                            'None]\n'
                            '\n'
                            '\n'
                            'def rebind_actors(bpy, ids, capsules):\n'
                            '    actors = {}\n'
                            '    for pid in ids:\n'
                            '        parts = {}\n'
                            '        for c in capsules:\n'
                            '            prefix = f"{pid}.{c.name}"\n'
                            '            parts[c.name] = (bpy.data.objects[prefix + ".start"],\n'
                            '                            bpy.data.objects[prefix + ".end"] if c.start != '
                            'c.end else None,\n'
                            '                            bpy.data.objects[prefix + ".body"] if c.start != '
                            'c.end else None)\n'
                            '        for side in ("left", "right"):\n'
                            '            parts[f"shoe.{side}"] = (bpy.data.objects[f"{pid}.{side}.shoe"], '
                            'None, None)\n'
                            '        actors[pid] = parts\n'
                            '    return actors\n'
                            '\n'
                            '\n'
                            'def bake_samples(bpy, built, clip, plan):\n'
                            '    from render_scene import set_actor\n'
                            '    scene, rig, capsules = (built[k] for k in ("scene", "rig", "capsules"))\n'
                            '    actors = built["actors"]\n'
                            '    shoes = {(pid, side): [] for pid in plan["ids"] for side in ("left", '
                            '"right")}\n'
                            '    bounds_min, bounds_max = [math.inf]*3, [-math.inf]*3\n'
                            '    for ordinal, frame in enumerate(clip["frames"], 1):\n'
                            '        number = frame["frame"]\n'
                            '        scene.frame_set(number)\n'
                            '        present = {p["id"] for p in frame["people"]}\n'
                            '        for pid, parts in actors.items():\n'
                            '            for obj in actor_objects(parts):\n'
                            '                obj.hide_render = obj.hide_viewport = pid not in present\n'
                            '                obj.keyframe_insert(data_path="hide_render", frame=number)\n'
                            '                obj.keyframe_insert(data_path="hide_viewport", frame=number)\n'
                            '        for person in frame["people"]:\n'
                            '            pid = person["id"]\n'
                            '            positions, surface = pose_state(rig, capsules, person)\n'
                            '            set_actor(actors[pid], positions, surface, capsules)\n'
                            '            for key, group in actors[pid].items():\n'
                            '                if key.startswith("shoe."):\n'
                            '                    continue\n'
                            '                for obj in (x for x in group if x is not None):\n'
                            '                    obj.keyframe_insert(data_path="location", frame=number)\n'
                            '                    obj.keyframe_insert(data_path="scale", frame=number)\n'
                            '                    rotation = ("rotation_quaternion" if obj.rotation_mode == '
                            '"QUATERNION"\n'
                            '                                else "rotation_euler")\n'
                            '                    obj.keyframe_insert(data_path=rotation, frame=number)\n'
                            '            for side, mesh in surface["shoes"].items():\n'
                            '                shoes[(pid, side)].append((number, [tuple(v) for v in '
                            'mesh["vertices"]]))\n'
                            '            for point in positions.values():\n'
                            '                for axis in range(3):\n'
                            '                    bounds_min[axis] = min(bounds_min[axis], point[axis] - '
                            '0.15)\n'
                            '                    bounds_max[axis] = max(bounds_max[axis], point[axis] + '
                            '0.15)\n'
                            '        if ordinal == 1 or ordinal % 12 == 0 or ordinal == '
                            'len(clip["frames"]):\n'
                            '            print(f"INSPECTION_BAKE {ordinal}/{len(clip[\'frames\'])} '
                            'source_frame={number}", flush=True)\n'
                            '    # The capture renderer normally rebuilds shoe meshes per frame. Bake those\n'
                            '    # exact sampled vertices only AFTER its last update, using native absolute\n'
                            '    # shape keys. No extra shoe deformation formula, driver or callback '
                            'exists.\n'
                            '    for (pid, side), samples in shoes.items():\n'
                            '        obj = actors[pid][f"shoe.{side}"][0]\n'
                            '        if not samples:\n'
                            '            raise ValueError(f"Actor has no sampled shoe state: {pid}")\n'
                            '        obj.data.vertices.foreach_set("co", flat_points(samples[0][1]))\n'
                            '        obj.data.update()\n'
                            '        keys_and_times = []\n'
                            '        for number, vertices in samples:\n'
                            '            shape = obj.shape_key_add(name=f"sample_{number:06d}", '
                            'from_mix=False)\n'
                            '            obj.data.shape_keys.use_relative = False\n'
                            '            shape.interpolation = "KEY_LINEAR"\n'
                            '            shape.data.foreach_set("co", flat_points(vertices))\n'
                            '            keys_and_times.append((number, float(shape.frame)))\n'
                            '        times = [value for _, value in keys_and_times]\n'
                            '        if any(b <= a for a, b in zip(times, times[1:])):\n'
                            '            raise RuntimeError("Blender did not assign increasing absolute '
                            'shape-key times")\n'
                            '        keys = obj.data.shape_keys\n'
                            '        for number, value in keys_and_times:\n'
                            '            keys.eval_time = value\n'
                            '            keys.keyframe_insert(data_path="eval_time", frame=number)\n'
                            '    return bounds_min, bounds_max\n'
                            '\n'
                            '\n'
                            'def add_inspector(bpy, built, bounds):\n'
                            '    from mathutils import Vector\n'
                            '    lo, hi = bounds\n'
                            '    target = Vector([(a+b)/2 for a, b in zip(lo, hi)])\n'
                            '    radius = max(0.5, math.dist(lo, hi)/2)\n'
                            '    bpy.ops.object.camera_add()\n'
                            '    cam = bpy.context.object\n'
                            '    cam.name = INSPECTOR\n'
                            '    cam.data.type = "PERSP"\n'
                            '    cam.data.lens = 35.0\n'
                            '    cam.data.sensor_fit = "HORIZONTAL"\n'
                            '    cam.data.sensor_width = 36.0\n'
                            '    size = (1100, 750)\n'
                            '    half_angle = math.atan(36.0 * (size[1]/size[0]) / (2 * cam.data.lens))\n'
                            '    distance = 1.15 * radius / math.sin(half_angle)\n'
                            '    cam.location = target + Vector((1.0, -1.0, 0.65)).normalized() * distance\n'
                            '    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", '
                            '"Y").to_euler()\n'
                            '    cam.data.clip_start = 0.05\n'
                            '    cam.data.clip_end = max(100.0, distance + 4*radius)\n'
                            '    if built.get("stage") is not None:\n'
                            '        # A closed room needs an explicit interior inspection start, not a\n'
                            '        # truth-fitted exterior camera looking through an opaque wall.\n'
                            '        initial = built["stage"]["inspection_start"]\n'
                            '        cam.location = initial["location_m"]\n'
                            '        target = Vector(initial["target_m"])\n'
                            '        distance = (target - cam.location).length\n'
                            '        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", '
                            '"Y").to_euler()\n'
                            '        cam.data.lens = initial["lens_mm"]\n'
                            '        size = tuple(built["stage"]["capture_rig"]["resolution"])\n'
                            '    cam["purpose"] = "inspection_only_not_a_capture_camera"\n'
                            '    scene = built["scene"]\n'
                            '    scene.camera = cam\n'
                            '    scene.render.resolution_x, scene.render.resolution_y = size\n'
                            '    scene.tool_settings.use_keyframe_insert_auto = False\n'
                            '    scene.render.use_lock_interface = True\n'
                            '    for other in scene.objects:\n'
                            '        if other != cam:\n'
                            '            freeze_transform(other)\n'
                            '    bpy.ops.object.select_all(action="DESELECT")\n'
                            '    cam.select_set(True)\n'
                            '    bpy.context.view_layer.objects.active = cam\n'
                            '    for screen in bpy.data.screens:\n'
                            '        for area in screen.areas:\n'
                            '            if area.type == "VIEW_3D":\n'
                            '                space = area.spaces.active\n'
                            '                space.shading.type = "SOLID"\n'
                            '                space.shading.color_type = "MATERIAL"\n'
                            '                space.overlay.show_extras = False\n'
                            '                space.lock_camera = True\n'
                            '                space.region_3d.view_perspective = "CAMERA"\n'
                            '                space.region_3d.view_camera_zoom = 0\n'
                            '                space.region_3d.view_location = target\n'
                            '                space.region_3d.view_distance = distance\n'
                            '    return cam\n'
                            '\n'
                            '\n'
                            'def verify_loaded(bpy, clip, plan, expected_cameras, source_sha):\n'
                            '    """Evaluate the reopened .blend. Never call set_actor during this '
                            'check."""\n'
                            '    from render_scene import audit_actor\n'
                            '    scene = bpy.context.scene\n'
                            '    if scene.get("dancemotion_inspection_schema") != SCHEMA or '
                            'scene.get("source_sha256") != source_sha:\n'
                            '        raise RuntimeError("Reopened file has incorrect inspection '
                            'provenance")\n'
                            '    rig = make_dancer()\n'
                            '    capsules = body_capsules(rig)\n'
                            '    actors = rebind_actors(bpy, plan["ids"], capsules)\n'
                            '    cameras = {name: (bpy.data.objects[name], spec["resolution"])\n'
                            '               for name, spec in expected_cameras.items()}\n'
                            '    inspector = bpy.data.objects[INSPECTOR]\n'
                            '    if scene.camera != inspector:\n'
                            '        raise RuntimeError("Inspection camera is not the active camera")\n'
                            '    if set(o.name for o in scene.objects if o.type == "CAMERA") != set(cameras) '
                            '| {INSPECTOR}:\n'
                            '        raise RuntimeError("Unexpected camera set in inspection export")\n'
                            '    if any(inspector.data == c.data for c, _ in cameras.values()):\n'
                            '        raise RuntimeError("Inspection camera shares a sensor data block")\n'
                            '    for obj, _ in cameras.values():\n'
                            '        if obj.animation_data or obj.data.animation_data or obj.parent or '
                            'obj.constraints:\n'
                            '            raise RuntimeError("A fixed camera has animation, constraints or a '
                            'parent")\n'
                            '    summary = {"shoe_vertices_checked": 0, "body_primitives_checked": 0,\n'
                            '               "max_shoe_vertex_error_m": 0.0, "max_body_transform_error_m": '
                            '0.0,\n'
                            '               "max_shoe_clearance_error_m": 0.0}\n'
                            '    camera_checks = visibility_checks = 0\n'
                            '    for ordinal, frame in enumerate(clip["frames"], 1):\n'
                            '        scene.frame_set(frame["frame"])\n'
                            '        bpy.context.view_layer.update()\n'
                            '        for name, (obj, size) in cameras.items():\n'
                            '            if signature(obj, size) != expected_cameras[name]:\n'
                            '                raise RuntimeError(f"Fixed camera changed at '
                            '{frame[\'frame\']}: {name}")\n'
                            '            camera_checks += 1\n'
                            '        present = {p["id"] for p in frame["people"]}\n'
                            '        for pid, parts in actors.items():\n'
                            '            for obj in actor_objects(parts):\n'
                            '                if obj.hide_render != (pid not in present) or obj.hide_viewport '
                            '!= (pid not in present):\n'
                            '                    raise RuntimeError(f"Incorrect presence of {pid} at '
                            '{frame[\'frame\']}")\n'
                            '                visibility_checks += 1\n'
                            '        depsgraph = bpy.context.evaluated_depsgraph_get()\n'
                            '        for person in frame["people"]:\n'
                            '            positions, surface = pose_state(rig, capsules, person)\n'
                            '            values = audit_actor(actors[person["id"]], positions, surface, '
                            'capsules, depsgraph)\n'
                            '            for key, value in values.items():\n'
                            '                summary[key] = max(summary[key], value) if '
                            'key.startswith("max_") else summary[key]+value\n'
                            '        if ordinal == 1 or ordinal % 12 == 0 or ordinal == '
                            'len(clip["frames"]):\n'
                            '            print(f"INSPECTION_READBACK_CHECK '
                            '{ordinal}/{len(clip[\'frames\'])}", flush=True)\n'
                            '    # Exercise the actual independent camera object at a sampled time. Moving '
                            'it\n'
                            '    # must not transform any body primitive or fixed camera. No images are '
                            'made.\n'
                            '    scene.frame_set(plan["frames"][len(plan["frames"])//2])\n'
                            '    bpy.context.view_layer.update()\n'
                            '    before = {o.name: [list(r) for r in o.matrix_world] for o in scene.objects '
                            'if o != inspector}\n'
                            '    original = inspector.matrix_world.copy()\n'
                            '    inspector.location.x += 1.0\n'
                            '    inspector.location.z += 0.5\n'
                            '    inspector.rotation_euler.z += 0.25\n'
                            '    bpy.context.view_layer.update()\n'
                            '    if inspector.matrix_world == original:\n'
                            '        raise RuntimeError("Inspection camera could not be moved")\n'
                            '    after = {o.name: [list(r) for r in o.matrix_world] for o in scene.objects '
                            'if o != inspector}\n'
                            '    if before != after:\n'
                            '        raise RuntimeError("Moving the inspector changed another scene '
                            'object")\n'
                            '    inspector.matrix_world = original\n'
                            '    scene.frame_set(plan["frames"][0])\n'
                            '    bpy.context.view_layer.update()\n'
                            '    return {"geometry_audit": summary, "fixed_camera_sample_checks": '
                            'camera_checks,\n'
                            '            "object_presence_checks": visibility_checks,\n'
                            '            "inspection_move_other_object_transforms_unchanged": True,\n'
                            '            "sample_geometry_tolerance_m": GEOMETRY_TOLERANCE_M,\n'
                            '            "verified_after_native_file_reopen": True}\n'
                            '\n'
                            '\n'
                            'README = """DANCEMOTION — INSPECTION ONLY\n'
                            '\n'
                            'This is a disposable native-animation export of the canonical JSON source.\n'
                            'No model was trained. No new capture dataset was produced.\n'
                            '\n'
                            'The extra inspection_camera is active and has its own perspective lens.\n'
                            'The original capture and diagnostic cameras retain their recorded transforms.\n'
                            'Other objects are selection/transform locked against accidental edits.\n'
                            'Those UI locks are not a security boundary.\n'
                            '\n'
                            'Move the mouse over the 3D view. Space plays/pauses; drag the timeline to '
                            'scrub.\n'
                            'In camera view, Camera to View is enabled: middle-mouse orbit,\n'
                            'Shift+middle-mouse pan, and normal zoom navigation move the inspector.\n'
                            'Numpad 0 toggles camera view. View > Navigation > Walk Navigation is '
                            'available.\n'
                            'Auto Keying is disabled: moving the inspector does not record a camera track.\n'
                            '\n'
                            'Body transforms and shoe absolute shape keys are native baked samples.\n'
                            'No add-ons, embedded executable scripts, drivers, or frame-change callbacks\n'
                            'are needed. Each source sample is checked after the .blend is reopened.\n'
                            'In-between interpolation is a preview, not new canonical motion evidence.\n'
                            '\n'
                            'Do not use this file as the capture source. Make scene changes in the '
                            'canonical\n'
                            'project; rebuild disposable previews. Saving this .blend does not edit source\n'
                            'JSON, existing PNGs, reports, or previous calibration exports.\n'
                            '"""\n'
                            '\n'
                            '\n'
                            'def main():\n'
                            '    parser = argparse.ArgumentParser(description=__doc__)\n'
                            '    parser.add_argument("source", type=Path)\n'
                            '    parser.add_argument("--reference-observations", type=Path,\n'
                            '                        help="Existing observation.v2 file for camera '
                            'comparison; never modified")\n'
                            '    parser.add_argument("--output-name", default="inspection_step30")\n'
                            '    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in '
                            'sys.argv else [])\n'
                            '    import bpy\n'
                            '    from render_scene import build_scene, owned_path, write_json\n'
                            '    name = require_name(args.output_name, "Output name")\n'
                            '    source = args.source.expanduser().resolve()\n'
                            '    source_relative = str(source.relative_to(ROOT))\n'
                            '    raw = source.read_bytes()\n'
                            '    source_sha = hashlib.sha256(raw).hexdigest()\n'
                            '    clip = json.loads(raw)\n'
                            '    plan = plan_scene(clip)\n'
                            '    stage_analysis = None\n'
                            '    if "stage" in clip:\n'
                            '        from box_stage import analyze_clip\n'
                            '        stage_analysis = analyze_clip(clip)\n'
                            '        if args.reference_observations:\n'
                            '            raise ValueError("Box-stage export cannot use an old orthographic '
                            'reference observation file")\n'
                            '    reference = None\n'
                            '    reference_sha = None\n'
                            '    if args.reference_observations:\n'
                            '        reference_path = args.reference_observations.expanduser().resolve()\n'
                            '        reference_path.relative_to(ROOT)\n'
                            '        reference_bytes = reference_path.read_bytes()\n'
                            '        reference_sha = hashlib.sha256(reference_bytes).hexdigest()\n'
                            '        reference = validate_reference(json.loads(reference_bytes), source_sha, '
                            'plan)\n'
                            '        del reference_bytes\n'
                            '    output = owned_path(Path("scenes") / f"{name}.blend")\n'
                            '    report = owned_path(Path("data") / f"{name}_report.json")\n'
                            '    for path in (output, report):\n'
                            '        if path.exists():\n'
                            '            raise ValueError(f"Refusing to overwrite {path}; choose another '
                            '--output-name")\n'
                            '    started = time.perf_counter()\n'
                            '    built = build_scene(clip)\n'
                            '    bpy.context.view_layer.update()\n'
                            '    fixed = {key: signature(cam, size) for key, (cam, size) in '
                            'built["cameras"].items()}\n'
                            '    camera_error = compare_camera_reference(fixed, reference) if reference is '
                            'not None else None\n'
                            '    bounds = bake_samples(bpy, built, clip, plan)\n'
                            '    add_inspector(bpy, built, bounds)\n'
                            '    scene = built["scene"]\n'
                            '    scene["dancemotion_inspection_schema"] = SCHEMA\n'
                            '    scene["source_manifest"] = source_relative\n'
                            '    scene["source_sha256"] = source_sha\n'
                            '    scene["capture_cameras_json"] = json.dumps(fixed, sort_keys=True, '
                            'allow_nan=False)\n'
                            '    scene["sample_frames_json"] = json.dumps(plan["frames"])\n'
                            '    notes = bpy.data.texts.new("INSPECTION_README.txt")\n'
                            '    notes.write(README)\n'
                            '    if stage_analysis is not None:\n'
                            '        notes.write("\\nBOX ROOM: 16 x 12 x 4 m interior, four fixed '
                            'perspective cameras.\\n"\n'
                            '                    "Source-defined EEVEE lighting; SOLID is a navigation '
                            'preview, not its illumination.\\n"\n'
                            '                    "The inspector starts inside the closed room. Moving '
                            'outside may show opaque walls.\\n"\n'
                            '                    "Generate a new canonical scene to change count or phase '
                            'grouping. No sensor dataset was rendered.\\n")\n'
                            '    scene.frame_set(plan["frames"][0])\n'
                            '    bpy.context.view_layer.update()\n'
                            '    output.parent.mkdir(parents=True, exist_ok=True)\n'
                            '    if source.read_bytes() != raw:\n'
                            '        raise RuntimeError("Source changed during export")\n'
                            '    print("INSPECTION_SAVE_AND_REOPEN", flush=True)\n'
                            '    bpy.ops.wm.save_as_mainfile(filepath=str(output), check_existing=False)\n'
                            '    # Discard transient construction state. Verify actual native evaluation,\n'
                            '    # with file-script auto-execution explicitly disabled.\n'
                            '    del built, scene\n'
                            '    bpy.ops.wm.open_mainfile(filepath=str(output), load_ui=False, '
                            'use_scripts=False)\n'
                            '    checks = verify_loaded(bpy, clip, plan, fixed, source_sha)\n'
                            '    if stage_analysis is not None:\n'
                            '        from stage_scene import verify_stage_loaded\n'
                            '        checks["box_stage"] = {"source_analysis": stage_analysis,\n'
                            '                               "native_checks": verify_stage_loaded(bpy, '
                            'clip)}\n'
                            '        print("BOX_STAGE_NATIVE_VERIFIED", flush=True)\n'
                            '    if source.read_bytes() != raw:\n'
                            '        raise RuntimeError("Source changed during readback")\n'
                            '    result = {\n'
                            '        "schema": SCHEMA, "status": "INSPECTION_SCENE_VERIFIED",\n'
                            '        "source_manifest": source_relative, "source_sha256": source_sha,\n'
                            '        "reference_observations_sha256": reference_sha,\n'
                            '        "reference_camera_max_component_error": camera_error,\n'
                            '        "blend_file": str(output.relative_to(ROOT)),\n'
                            '        "blend_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),\n'
                            '        "source_samples": len(plan["frames"]), "fps": plan["fps"],\n'
                            '        "person_count": len(plan["ids"]), "person_states_checked": '
                            'plan["person_states"],\n'
                            '        "fixed_camera_count": len(fixed), "fixed_cameras": fixed,\n'
                            '        "inspection_camera": INSPECTOR, "blender_version": '
                            'bpy.app.version_string,\n'
                            '        **checks, "elapsed_seconds": time.perf_counter()-started,\n'
                            '        "limitations": ["Native sampled playback and geometry checks, not '
                            'trained-observer evaluation",\n'
                            '                        "No box room or scene-light variation added by this '
                            'inspection step",\n'
                            '                        "Original fixed cameras remain orthographic test '
                            'cameras",\n'
                            '                        "Inspection camera is privileged and excluded from '
                            'sensor annotations",\n'
                            '                        "Between-sample interpolation is a preview, not '
                            'canonical simulation truth",\n'
                            '                        "GUI navigation, playback smoothness and visual '
                            'acceptance require operator inspection",\n'
                            '                        "UI locks can be manually overridden; source JSON '
                            'remains authoritative"],\n'
                            '    }\n'
                            '    if stage_analysis is not None:\n'
                            '        result["limitations"] = [\n'
                            '            "Native room/playback integrity, not a trained observer or a new '
                            'capture dataset",\n'
                            '            "Source-defined ceiling-light setup; rendered illumination quality '
                            'is not checked by this native geometry audit",\n'
                            '            "Fixed ideal perspective cameras; no lens distortion, calibration '
                            'recovery or capture-label export",\n'
                            '            "Existing releve only: unison or three phase groups, no locomotion '
                            'or biomechanical validity",\n'
                            '            "Inspection camera is privileged and excluded from sensor '
                            'annotations",\n'
                            '            "Between-sample interpolation is a preview, not canonical '
                            'simulation truth",\n'
                            '            "GUI playback smoothness, navigation and scene-light appearance '
                            'require operator inspection",\n'
                            '            "UI locks can be manually overridden; source JSON remains '
                            'authoritative"]\n'
                            '    write_json(report, result)\n'
                            '    print("INSPECTION_SCENE_VERIFIED", flush=True)\n'
                            '    print(f"Samples: {len(plan[\'frames\'])} | People: {len(plan[\'ids\'])} | '
                            'Fixed cameras: {len(fixed)} + 1 inspector")\n'
                            '    print("Readback geometry:", checks["geometry_audit"])\n'
                            '    print("Scene:", output)\n'
                            '    print("Report:", report)\n'
                            '    print("Open the .blend to check camera navigation and timeline playback '
                            'locally.")\n'
                            '\n'
                            '\n'
                            'if __name__ == "__main__":\n'
                            '    main()\n',
 'src/lighting_study.py': '"""Render three lighting-only stills from an already verified native room scene.\n'
                          '\n'
                          'Run through Blender 5.0.1. Does not bake animation, train, save a .blend, alter\n'
                          'existing source, or claim calibrated perspective annotations. Each rendered\n'
                          'variant gets a complete derived source JSON with only stage.lighting changed.\n'
                          '"""\n'
                          'from __future__ import annotations\n'
                          'import argparse\n'
                          'import copy\n'
                          'import hashlib\n'
                          'import json\n'
                          'from pathlib import Path\n'
                          'import struct\n'
                          'import sys\n'
                          'import time\n'
                          '\n'
                          'ROOT = Path(__file__).resolve().parents[1]\n'
                          "if str(ROOT/'src') not in sys.path:\n"
                          "    sys.path.insert(0, str(ROOT/'src'))\n"
                          'from box_stage import digest, publish_json, validate_stage\n'
                          'from scene_contract import require_name\n'
                          'from stage_lighting import PRESETS, lighting_spec\n'
                          '\n'
                          '\n'
                          'def require(value, message):\n'
                          '    if not value:\n'
                          '        raise ValueError(message)\n'
                          '\n'
                          '\n'
                          'def owned_path(relative: str | Path, root: Path | None = None) -> Path:\n'
                          '    root = ROOT if root is None else root\n'
                          '    rel = Path(relative)\n'
                          "    require(not rel.is_absolute() and '..' not in rel.parts, 'Expected "
                          "project-relative path')\n"
                          '    p = root/rel\n'
                          '    for part in (p, *p.parents):\n'
                          '        if part == root:\n'
                          '            break\n'
                          "        require(not part.is_symlink(), f'Refusing symlink: {part}')\n"
                          '    p.resolve().relative_to(root.resolve())\n'
                          '    return p\n'
                          '\n'
                          '\n'
                          'def sha_file(path: Path) -> str:\n'
                          '    result = hashlib.sha256()\n'
                          "    with path.open('rb') as stream:\n"
                          "        for block in iter(lambda:stream.read(1024*1024), b''):\n"
                          '            result.update(block)\n'
                          '    return result.hexdigest()\n'
                          '\n'
                          '\n'
                          'def fixed_source(clip: dict) -> dict:\n'
                          '    value = copy.deepcopy(clip)\n'
                          "    value['stage'].pop('lighting')\n"
                          '    return value\n'
                          '\n'
                          '\n'
                          'def variants(clip: dict) -> dict:\n'
                          "    validate_stage(clip['stage'])\n"
                          '    result = {}\n'
                          '    for name in PRESETS:\n'
                          '        value = copy.deepcopy(clip)\n'
                          "        value['stage']['lighting'] = lighting_spec(name)\n"
                          "        validate_stage(value['stage'])\n"
                          "        require(fixed_source(value) == fixed_source(clip), 'Non-lighting source "
                          "changed')\n"
                          '        result[name] = value\n'
                          '    return result\n'
                          '\n'
                          '\n'
                          'def verify_provenance(report: dict, source_sha: str, blend_sha: str) -> None:\n'
                          "    require(report.get('schema') == 'dancemotion.inspection_scene.v1'\n"
                          "            and report.get('status') == 'INSPECTION_SCENE_VERIFIED',\n"
                          "            'Expected a completed native inspection report')\n"
                          "    require(report.get('verified_after_native_file_reopen') is True,\n"
                          "            'Report lacks native readback acceptance')\n"
                          "    require(report.get('box_stage', {}).get('native_checks', {}).get('status')\n"
                          "            == 'BOX_STAGE_NATIVE_VERIFIED', 'Report lacks box-stage native "
                          "checks')\n"
                          "    require(report.get('source_sha256') == source_sha, 'Canonical source hash "
                          "mismatch')\n"
                          "    require(report.get('blend_sha256') == blend_sha,\n"
                          "            'Saved scene differs from verified file; preserve it and use the "
                          "original verified export')\n"
                          '\n'
                          '\n'
                          'def png_header(path: Path, expected_size: tuple[int, int]) -> dict:\n'
                          "    with path.open('rb') as stream:\n"
                          '        head = stream.read(33)\n'
                          "    require(len(head) == 33 and head[:8] == b'\\x89PNG\\r\\n\\x1a\\n'\n"
                          "            and head[12:16] == b'IHDR', 'Missing/invalid rendered PNG header')\n"
                          "    width, height = struct.unpack('>II', head[16:24])\n"
                          "    require((width,height) == expected_size, 'Rendered PNG has unexpected "
                          "dimensions')\n"
                          "    require(head[24] == 8 and head[25] == 2, 'Expected 8-bit RGB PNG')\n"
                          "    return {'width':width, 'height':height, 'bytes':path.stat().st_size,\n"
                          "            'sha256':sha_file(path)}\n"
                          '\n'
                          '\n'
                          'def nonlighting_snapshot(bpy, scene, size):\n'
                          '    """Hash evaluated mesh coordinates and all camera/other-object transforms.\n'
                          '\n'
                          '    This is an invariance check at the selected sample, not re-certification of\n'
                          '    all animation frames. Original animation provenance comes from file hashes.\n'
                          '    """\n'
                          '    from inspection_scene import signature\n'
                          '    graph = bpy.context.evaluated_depsgraph_get()\n'
                          '    h = hashlib.sha256(); mesh_vertices = 0\n'
                          '    cameras = {}; object_count = 0\n'
                          '    for obj in sorted(scene.objects, key=lambda o:o.name):\n'
                          "        if obj.type == 'LIGHT':\n"
                          '            continue\n'
                          '        evaluated = obj.evaluated_get(graph)\n'
                          "        metadata = {'name':obj.name, 'type':obj.type, "
                          "'hide_render':obj.hide_render,\n"
                          "                    'matrix_world':[list(row) for row in "
                          'evaluated.matrix_world]}\n'
                          "        if obj.type == 'CAMERA':\n"
                          '            cameras[obj.name] = signature(evaluated, size)\n'
                          "            metadata['camera'] = cameras[obj.name]\n"
                          "            metadata['dof'] = obj.data.dof.use_dof\n"
                          "        if obj.type == 'MESH':\n"
                          '            mesh = evaluated.to_mesh()\n'
                          '            try:\n'
                          "                metadata['material_names'] = [m.name if m else None for m in "
                          'mesh.materials]\n'
                          "                metadata['vertex_count'] = len(mesh.vertices)\n"
                          "                metadata['polygons'] = [list(p.vertices) for p in mesh.polygons]\n"
                          '                '
                          'h.update(json.dumps(metadata,sort_keys=True,allow_nan=False).encode())\n'
                          '                for vertex in mesh.vertices:\n'
                          "                    h.update(struct.pack('>ddd', *vertex.co))\n"
                          '                mesh_vertices += len(mesh.vertices)\n'
                          '            finally:\n'
                          '                evaluated.to_mesh_clear()\n'
                          '        else:\n'
                          '            '
                          'h.update(json.dumps(metadata,sort_keys=True,allow_nan=False).encode())\n'
                          '        object_count += 1\n'
                          "    return {'sha256':h.hexdigest(), 'objects':object_count,\n"
                          "            'evaluated_mesh_vertices':mesh_vertices, 'cameras':cameras,\n"
                          "            'frame':scene.frame_current, 'subframe':scene.frame_subframe}\n"
                          '\n'
                          '\n'
                          'def color_settings(scene):\n'
                          "    return {'view_transform':scene.view_settings.view_transform,\n"
                          "            'look':scene.view_settings.look, "
                          "'exposure':scene.view_settings.exposure,\n"
                          "            'gamma':scene.view_settings.gamma,\n"
                          "            'display_device':scene.display_settings.display_device}\n"
                          '\n'
                          '\n'
                          'def main():\n'
                          '    parser = argparse.ArgumentParser(description=__doc__)\n'
                          "    parser.add_argument('--report', "
                          "default='data/box_stage_10_inspection_report.json')\n"
                          "    parser.add_argument('--camera', default='room_NE')\n"
                          "    parser.add_argument('--frame', type=int, default=37)\n"
                          "    parser.add_argument('--samples', type=int, default=128)\n"
                          "    parser.add_argument('--output-name', default='lighting_step32')\n"
                          "    argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []\n"
                          '    args = parser.parse_args(argv)\n'
                          "    name = require_name(args.output_name,'Output name')\n"
                          "    require(1 <= args.samples <= 1024, 'Render samples must be between 1 and "
                          "1024')\n"
                          '    report_path = owned_path(args.report)\n'
                          '    report = json.loads(report_path.read_bytes())\n'
                          "    source_path = owned_path(report['source_manifest'])\n"
                          "    blend_path = owned_path(report['blend_file'])\n"
                          '    source_sha, blend_sha = sha_file(source_path), sha_file(blend_path)\n'
                          '    verify_provenance(report,source_sha,blend_sha)\n'
                          '    clip = json.loads(source_path.read_bytes())\n'
                          '    proposed = variants(clip)\n'
                          "    rig = clip['stage']['capture_rig']\n"
                          "    require(args.camera in {c['id'] for c in rig['cameras']}, 'Choose a fixed "
                          "recording camera')\n"
                          "    require(args.frame in {f['frame'] for f in clip['frames']}, 'Frame is not a "
                          "source sample')\n"
                          "    data_dir, image_dir = owned_path('data/'+name), owned_path('renders/'+name)\n"
                          "    require(not data_dir.exists() and not image_dir.exists(), 'Output exists; use "
                          "a fresh --output-name')\n"
                          '    import bpy\n'
                          '    from inspection_scene import signature\n'
                          '    from stage_scene import apply_lighting, verify_lighting\n'
                          "    require(bpy.app.version[:2] == (5,0), 'This native study targets Blender "
                          "5.0.x')\n"
                          '    started = time.perf_counter()\n'
                          "    print('LIGHTING_STUDY_LOAD_VERIFIED_SCENE',flush=True)\n"
                          '    '
                          'bpy.ops.wm.open_mainfile(filepath=str(blend_path),use_scripts=False,load_ui=False)\n'
                          '    scene = bpy.context.scene\n'
                          '    scene.frame_set(args.frame);bpy.context.view_layer.update()\n'
                          "    size = tuple(rig['resolution'])\n"
                          "    for cam in rig['cameras']:\n"
                          "        obj = scene.objects.get(cam['id'])\n"
                          "        require(obj is not None and obj.type == 'CAMERA', 'Missing recording "
                          "camera')\n"
                          "        require(signature(obj,size) == report['fixed_cameras'][cam['id']],\n"
                          "                'Loaded recording camera differs from its verified report')\n"
                          "    verify_lighting(bpy, scene, clip['stage']['lighting'])\n"
                          '    scene.camera = scene.objects[args.camera]\n'
                          '    scene.render.resolution_x,scene.render.resolution_y = size\n'
                          '    scene.render.resolution_percentage = 100\n'
                          '    scene.render.pixel_aspect_x,scene.render.pixel_aspect_y = '
                          "rig['pixel_aspect']\n"
                          '    scene.render.use_border = False\n'
                          '    scene.render.use_compositing = False\n'
                          '    scene.render.use_sequencer = False\n'
                          '    scene.render.film_transparent = False\n'
                          "    scene.render.image_settings.file_format = 'PNG'\n"
                          "    scene.render.image_settings.color_mode = 'RGB'\n"
                          "    scene.render.image_settings.color_depth = '8'\n"
                          '    scene.eevee.taa_render_samples = args.samples\n'
                          '    scene.eevee.shadow_ray_count = 4\n'
                          '    scene.eevee.shadow_step_count = 8\n'
                          "    require(scene.eevee.use_shadows, 'EEVEE shadow casting is disabled')\n"
                          '    frozen = nonlighting_snapshot(bpy,scene,size)\n'
                          '    colors = color_settings(scene)\n'
                          '    data_dir.mkdir(parents=True,exist_ok=False)\n'
                          '    image_dir.mkdir(parents=True,exist_ok=False)\n'
                          '    outputs = []\n'
                          '    for ordinal,(preset,value) in enumerate(proposed.items(),1):\n'
                          "        print(f'LIGHTING_STUDY_RENDER {ordinal}/{len(proposed)} {preset} "
                          "frame={args.frame}',flush=True)\n"
                          "        source_out = data_dir/(preset+'.json')\n"
                          '        publish_json(source_out,value)\n'
                          "        lighting_check = apply_lighting(bpy,scene,value['stage']['lighting'])\n"
                          '        before = nonlighting_snapshot(bpy,scene,size)\n'
                          "        require(before == frozen, 'Lighting application changed geometry, cameras "
                          "or source time')\n"
                          "        require(color_settings(scene) == colors, 'Color management changed "
                          "between variants')\n"
                          "        image = image_dir/(preset+'.png')\n"
                          "        require(not image.exists(), 'Image output became occupied')\n"
                          '        scene.render.filepath = str(image)\n'
                          '        begin = time.perf_counter()\n'
                          '        bpy.ops.render.render(write_still=True)\n'
                          '        elapsed = time.perf_counter()-begin\n'
                          '        require(nonlighting_snapshot(bpy,scene,size) == frozen,\n'
                          "                'Render changed the frozen geometry/camera/time state')\n"
                          "        verify_lighting(bpy,scene,value['stage']['lighting'])\n"
                          '        info = png_header(image,size)\n'
                          '        '
                          "outputs.append({'preset':preset,'source':str(source_out.relative_to(ROOT)),\n"
                          '            '
                          "'source_sha256':sha_file(source_out),'lighting':value['stage']['lighting'],\n"
                          '            '
                          "'lighting_sha256':digest(value['stage']['lighting']),'native_lighting':lighting_check,\n"
                          "            'image':str(image.relative_to(ROOT)), 'image_integrity':info,\n"
                          "            'render_seconds':elapsed,'nonlighting_unchanged':True})\n"
                          "        print(f'LIGHTING_STUDY_IMAGE_SAVED {preset} "
                          "{size[0]}x{size[1]}',flush=True)\n"
                          '    require(sha_file(source_path) == source_sha and sha_file(blend_path) == '
                          'blend_sha,\n'
                          "            'An input file changed during the study')\n"
                          "    result = {'schema':'dancemotion.lighting_study.v1', "
                          "'status':'LIGHTING_STUDY_RENDERED',\n"
                          '        '
                          "'source_manifest':str(source_path.relative_to(ROOT)),'source_sha256':source_sha,\n"
                          '        '
                          "'verified_blend':str(blend_path.relative_to(ROOT)),'blend_sha256':blend_sha,\n"
                          '        '
                          "'inspection_report':args.report,'inspection_report_sha256':sha_file(report_path),\n"
                          '        '
                          "'camera':args.camera,'frame':args.frame,'time_seconds':(args.frame-1)/clip['fps'],\n"
                          "        'resolution':list(size),'blender_version':bpy.app.version_string,\n"
                          "        'render_settings':{'engine':scene.render.engine,'samples':args.samples,\n"
                          "                           'shadow_rays':scene.eevee.shadow_ray_count,\n"
                          "                           'shadow_steps':scene.eevee.shadow_step_count,\n"
                          "                           'color_management':colors},\n"
                          "        'nonlighting_snapshot':frozen, 'outputs':outputs,\n"
                          "        'elapsed_seconds':time.perf_counter()-started,\n"
                          "        'limitations':['Rendered stills, not new perspective annotations or a "
                          "training dataset',\n"
                          "            'Image headers/hashes and lighting/state invariance checked, not "
                          "image quality',\n"
                          "            'Only one source sample; no temporal illumination or shadow-flicker "
                          "acceptance',\n"
                          "            'Single-soft versus single-small changes emitter size only at fixed "
                          "total power',\n"
                          "            'Neutral comparison also changes number of lights, total power and "
                          "World strength',\n"
                          "            'No physical calibration, indirect-light convergence or real-world "
                          "lighting coverage established']}\n"
                          "    result_path=data_dir/'report.json';publish_json(result_path,result)\n"
                          "    print('LIGHTING_STUDY_RENDERED',flush=True)\n"
                          "    print('Images: 3 | Fixed recording camera:',args.camera,'| Source "
                          "frame:',args.frame,flush=True)\n"
                          "    print('Report:',result_path,flush=True)\n"
                          "    print('Input JSON and .blend unchanged. Visual acceptance remains an operator "
                          "check.',flush=True)\n"
                          '\n'
                          '\n'
                          "if __name__ == '__main__':\n"
                          '    main()\n',
 'src/stage_lighting.py': '"""White, downward-facing ceiling area lights: one canonical explicit structure.\n'
                          '\n'
                          'Presets only construct data. The renderer never dispatches on a preset name.\n'
                          'No camera, geometry, motion or learned-observer settings belong in this module.\n'
                          'The existing neutral source specification remains byte-for-value identical.\n'
                          '"""\n'
                          'from __future__ import annotations\n'
                          'import math\n'
                          '\n'
                          "PRESETS = ('neutral', 'single_soft', 'single_small')\n"
                          'CEILING_POSITIONS = ((-4., -2.5, 3.8), (-4., 2.5, 3.8),\n'
                          '                     (4., -2.5, 3.8), (4., 2.5, 3.8))\n'
                          "_KEYS = {'profile', 'engine', 'world_strength', 'area_power_w', 'area_size_m', "
                          "'positions_m'}\n"
                          '\n'
                          '\n'
                          'def validate_lighting(spec: dict) -> dict:\n'
                          '    if not isinstance(spec, dict) or set(spec) != _KEYS:\n'
                          "        raise ValueError('Lighting must contain exactly the declared "
                          "ceiling-light fields')\n"
                          "    if spec['profile'] != 'neutral_area_lights.v1' or spec['engine'] != "
                          "'BLENDER_EEVEE':\n"
                          "        raise ValueError('Unsupported lighting profile or rendering engine')\n"
                          '    # Bounds describe this construction fixture, not a claim to cover all '
                          'lighting.\n'
                          "    for name, lo, hi in (('world_strength', 0., 1.), ('area_power_w', 0., "
                          '10000.),\n'
                          "                         ('area_size_m', 0.05, 4.)):\n"
                          '        value = spec[name]\n'
                          '        if (isinstance(value, bool) or not isinstance(value, (int, float))\n'
                          '                or not math.isfinite(value) or not lo <= value <= hi):\n'
                          "            raise ValueError(f'{name} must be a finite number in [{lo}, {hi}]')\n"
                          "    positions = spec['positions_m']\n"
                          '    if not isinstance(positions, list) or not 1 <= len(positions) <= 4:\n'
                          "        raise ValueError('Select one through four ceiling fixtures')\n"
                          '    seen = set()\n'
                          '    for point in positions:\n'
                          '        if (not isinstance(point, list) or len(point) != 3\n'
                          '                or any(isinstance(v, bool) or not isinstance(v, (int, float))\n'
                          '                       or not math.isfinite(v) for v in point)):\n'
                          "            raise ValueError('Each ceiling-light position must be a finite "
                          "3-vector')\n"
                          '        key = tuple(point)\n'
                          '        if key not in CEILING_POSITIONS or key in seen:\n'
                          "            raise ValueError('Ceiling positions must be distinct members of the "
                          "existing fixture')\n"
                          '        seen.add(key)\n'
                          '    return spec\n'
                          '\n'
                          '\n'
                          "def lighting_spec(name: str = 'neutral') -> dict:\n"
                          '    if name not in PRESETS:\n'
                          "        raise ValueError(f'Unknown lighting preset: {name!r}')\n"
                          "    value = {'profile': 'neutral_area_lights.v1', 'engine': 'BLENDER_EEVEE',\n"
                          "             'world_strength': 0.08 if name == 'neutral' else 0.,\n"
                          "             'area_power_w': 1000.,\n"
                          "             'area_size_m': 0.25 if name == 'single_small' else 4.,\n"
                          "             'positions_m': [list(p) for p in (CEILING_POSITIONS if name == "
                          "'neutral'\n"
                          '                                              else CEILING_POSITIONS[-1:])]}\n'
                          '    return validate_lighting(value)\n',
 'src/stage_scene.py': '"""Blender adapter for the explicit box-stage environment.\n'
                       '\n'
                       'No motion law, actor rig, shoe deformation or second animation path lives here.\n'
                       'Actors and native playback continue through render_scene and inspection_scene.\n'
                       'This step does not export perspective sensor annotations or surface rays.\n'
                       '"""\n'
                       'from __future__ import annotations\n'
                       'import itertools\n'
                       'import math\n'
                       '\n'
                       'from box_stage import camera_matrix, project, validate_stage\n'
                       'from stage_lighting import validate_lighting\n'
                       '\n'
                       '\n'
                       'def room_objects(spec):\n'
                       "    w,d,h=spec['room']['interior_m'];t=spec['room']['wall_thickness_m']\n"
                       '    return {\n'
                       "        'Ground':((0,0,-t/2),(w+2*t,d+2*t,t),'floor'),\n"
                       "        'Room.WallEast':((w/2+t/2,0,h/2),(t,d+2*t,h),'wall'),\n"
                       "        'Room.WallWest':((-w/2-t/2,0,h/2),(t,d+2*t,h),'wall'),\n"
                       "        'Room.WallNorth':((0,d/2+t/2,h/2),(w,t,h),'wall'),\n"
                       "        'Room.WallSouth':((0,-d/2-t/2,h/2),(w,t,h),'wall'),\n"
                       "        'Room.Ceiling':((0,0,h+t/2),(w+2*t,d+2*t,t),'ceiling'),\n"
                       '    }\n'
                       '\n'
                       '\n'
                       'def build_environment(bpy, scene, spec, colors, ids):\n'
                       '    from mathutils import Vector\n'
                       '    from render_scene import material\n'
                       '    validate_stage(spec)\n'
                       '    # SOLID viewport remains an inexpensive inspection mode. EEVEE is configured\n'
                       '    # for the native scene so optional Rendered view uses these actual lights.\n'
                       "    scene.render.engine=spec['lighting']['engine']\n"
                       "    colors['floor']=material('RoomFloor',(0.24,0.20,0.16))\n"
                       "    colors['wall']=material('RoomWalls',(0.65,0.68,0.72))\n"
                       "    colors['ceiling']=material('RoomCeiling',(0.8,0.8,0.8))\n"
                       '    for mat in colors.values():\n'
                       '        mat.use_nodes=True\n'
                       '        nodes=mat.node_tree.nodes\n'
                       "        shader=next((n for n in nodes if n.type=='BSDF_PRINCIPLED'),None)\n"
                       "        if shader is None: raise RuntimeError('Expected Principled shader in new "
                       "material')\n"
                       "        shader.inputs['Base Color'].default_value=mat.diffuse_color\n"
                       "        shader.inputs['Roughness'].default_value=0.75\n"
                       '    for name,(center,size,kind) in room_objects(spec).items():\n'
                       '        bpy.ops.mesh.primitive_cube_add(size=1,location=center)\n'
                       '        obj=bpy.context.object;obj.name=name;obj.scale=size\n'
                       "        obj.data.materials.append(colors[kind]);obj['purpose']='fixed_room_surface'\n"
                       "    apply_lighting(bpy, scene, spec['lighting'])\n"
                       "    rig=spec['capture_rig'];cameras={};scopes={}\n"
                       "    for setting in rig['cameras']:\n"
                       "        name=setting['id'];data=bpy.data.cameras.new(name)\n"
                       '        cam=bpy.data.objects.new(name,data);scene.collection.objects.link(cam)\n'
                       "        cam.location=setting['location_m']\n"
                       '        '
                       "cam.rotation_euler=(Vector(setting['target_m'])-cam.location).to_track_quat('-Z','Y').to_euler()\n"
                       '        '
                       "data.type='PERSP';data.lens=rig['lens_mm'];data.sensor_fit=rig['sensor_fit']\n"
                       '        '
                       "data.sensor_width=rig['sensor_width_mm'];data.sensor_height=rig['sensor_height_mm']\n"
                       '        '
                       "data.shift_x,data.shift_y=rig['shift'];data.clip_start,data.clip_end=rig['clip_m']\n"
                       "        data.dof.use_dof=False;cam['purpose']='fixed_recording_camera'\n"
                       "        cameras[name]=(cam,tuple(rig['resolution']))\n"
                       "        scopes[name]={'purpose':'scene','target_ids':ids,'coverage':'body'}\n"
                       "    return bpy.data.objects['Ground'],cameras,scopes\n"
                       '\n'
                       '\n'
                       'def apply_lighting(bpy, scene, lighting):\n'
                       '    """Apply explicit ceiling-light data; never touch bodies, cameras or materials.\n'
                       '\n'
                       '    The same adapter is used during scene construction and the lighting study.\n'
                       '    Only the owned room light objects may be removed. No .blend is saved here.\n'
                       '    """\n'
                       '    validate_lighting(lighting)\n'
                       "    previous = [o for o in scene.objects if o.type == 'LIGHT']\n"
                       "    if any(o.get('purpose') != 'fixed_room_light' for o in previous):\n"
                       "        raise RuntimeError('Unexpected non-room light; refusing to replace it')\n"
                       '    world = scene.world\n'
                       '    if world is None:\n'
                       "        world = bpy.data.worlds.new('RoomWorld')\n"
                       '        scene.world = world\n'
                       '    # Blender 5.0 worlds always use nodes. Do not access deprecated use_nodes.\n'
                       '    if world.node_tree is None:\n'
                       "        raise RuntimeError('Expected a Blender 5.0 world node tree')\n"
                       "    background = next((n for n in world.node_tree.nodes if n.type == 'BACKGROUND'), "
                       'None)\n'
                       '    if background is None:\n'
                       "        raise RuntimeError('Expected World Background node')\n"
                       '    if world.animation_data or world.node_tree.animation_data:\n'
                       "        raise RuntimeError('Animated world is outside the lighting fixture')\n"
                       '    for obj in previous:\n'
                       '        data = obj.data\n'
                       '        bpy.data.objects.remove(obj, do_unlink=True)\n'
                       '        if data.users == 0:\n'
                       '            bpy.data.lights.remove(data)\n'
                       "    scene.render.engine = lighting['engine']\n"
                       "    background.inputs['Color'].default_value = (1., 1., 1., 1.)\n"
                       "    background.inputs['Strength'].default_value = lighting['world_strength']\n"
                       "    for index, pos in enumerate(lighting['positions_m'], 1):\n"
                       "        name = f'Room.Light{index:02d}'\n"
                       "        data = bpy.data.lights.new(name, 'AREA')\n"
                       "        data.energy = lighting['area_power_w']\n"
                       "        data.shape = 'DISK'\n"
                       "        data.size = lighting['area_size_m']\n"
                       '        data.color = (1., 1., 1.)\n'
                       '        data.normalize = True\n'
                       '        data.use_temperature = False\n'
                       '        data.use_shadow = True\n'
                       '        obj = bpy.data.objects.new(name, data)\n'
                       '        scene.collection.objects.link(obj)\n'
                       '        obj.location = pos\n'
                       '        obj.rotation_euler = (0., 0., 0.)\n'
                       "        obj['purpose'] = 'fixed_room_light'\n"
                       '        obj.hide_select = True\n'
                       '        obj.lock_location = obj.lock_rotation = obj.lock_scale = (True, True, True)\n'
                       '    bpy.context.view_layer.update()\n'
                       '    return verify_lighting(bpy, scene, lighting)\n'
                       '\n'
                       '\n'
                       'def verify_lighting(bpy, scene, lighting):\n'
                       '    """Read actual settings without changing them; not an image-quality score."""\n'
                       '    validate_lighting(lighting)\n'
                       "    if scene.render.engine != lighting['engine']:\n"
                       "        raise RuntimeError('Lighting engine changed')\n"
                       "    lights = [o for o in scene.objects if o.type == 'LIGHT']\n"
                       "    if len(lights) != len(lighting['positions_m']):\n"
                       "        raise RuntimeError('Unexpected room light count')\n"
                       '    recorded = []\n'
                       "    for i, pos in enumerate(lighting['positions_m'], 1):\n"
                       "        obj = scene.objects.get(f'Room.Light{i:02d}')\n"
                       "        if obj is None or obj.type != 'LIGHT' or obj.get('purpose') != "
                       "'fixed_room_light':\n"
                       "            raise RuntimeError('Missing or unexpected room light')\n"
                       '        _static(obj)\n'
                       '        data = obj.data\n'
                       "        if data.animation_data or data.type != 'AREA' or data.shape != 'DISK':\n"
                       "            raise RuntimeError('Room light has changed type/animation')\n"
                       '        if (any(not _close(a,b) for a,b in zip(obj.location,pos))\n'
                       '                or any(abs(a)>1e-8 for a in obj.rotation_euler)\n'
                       '                or any(not _close(a,1.) for a in obj.scale)):\n'
                       "            raise RuntimeError('Room light placement or scale changed')\n"
                       "        if (not _close(data.energy,lighting['area_power_w'])\n"
                       "                or not _close(data.size,lighting['area_size_m'])\n"
                       '                or any(not _close(a,1.) for a in data.color)):\n'
                       "            raise RuntimeError('Room light energy, size or color changed')\n"
                       '        if not data.use_shadow or not data.normalize or data.use_temperature:\n'
                       "            raise RuntimeError('Room light shadow/normalization/color semantics "
                       "changed')\n"
                       "        recorded.append({'name':obj.name, 'location_m':list(obj.location),\n"
                       "                         'power_w':data.energy, 'size_m':data.size,\n"
                       "                         'normalize':data.normalize, 'shadows':data.use_shadow,\n"
                       "                         'shadow_jitter':data.use_shadow_jitter})\n"
                       '    world = scene.world\n'
                       '    if world is None or world.node_tree is None:\n'
                       "        raise RuntimeError('Missing room world node tree')\n"
                       '    if world.animation_data or world.node_tree.animation_data:\n'
                       "        raise RuntimeError('Animated world is outside the lighting fixture')\n"
                       "    bg = next((n for n in world.node_tree.nodes if n.type == 'BACKGROUND'), None)\n"
                       '    if bg is None or not '
                       "_close(bg.inputs['Strength'].default_value,lighting['world_strength']):\n"
                       "        raise RuntimeError('World illumination changed')\n"
                       "    if any(not _close(a,1.) for a in bg.inputs['Color'].default_value):\n"
                       "        raise RuntimeError('World color changed')\n"
                       "    return {'light_count':len(lights), 'lights':recorded,\n"
                       "            'world_strength':bg.inputs['Strength'].default_value}\n"
                       '\n'
                       '\n'
                       'def _close(a,b,tol=2e-6):\n'
                       '    return math.isfinite(float(a)) and abs(float(a)-float(b)) <= tol\n'
                       '\n'
                       '\n'
                       'def _static(obj):\n'
                       '    if obj.animation_data or obj.parent or obj.constraints or obj.modifiers:\n'
                       "        raise RuntimeError(f'Fixed room object changed behavior: {obj.name}')\n"
                       '\n'
                       '\n'
                       'def verify_stage_loaded(bpy,clip):\n'
                       '    """Read evaluated saved objects; never reset a body or camera from truth."""\n'
                       '    from bpy_extras.object_utils import world_to_camera_view\n'
                       '    from mathutils import Vector\n'
                       '    from kinematics import make_dancer\n'
                       '    '
                       "spec=validate_stage(clip['stage']);scene=bpy.context.scene;rig=spec['capture_rig']\n"
                       "    if scene.render.engine!=spec['lighting']['engine']:\n"
                       "        raise RuntimeError('Room rendering engine changed')\n"
                       '    shell_checks=0\n'
                       '    for name,(center,size,kind) in room_objects(spec).items():\n'
                       '        obj=bpy.data.objects.get(name)\n'
                       "        if obj is None or obj.type!='MESH':raise RuntimeError(f'Missing room "
                       "surface: {name}')\n"
                       '        _static(obj)\n'
                       "        if len(obj.data.vertices)!=8:raise RuntimeError(f'Changed room mesh: "
                       "{name}')\n"
                       '        points=[obj.matrix_world@v.co for v in obj.data.vertices]\n'
                       '        actual=[tuple(min(p[a] for p in points) for a in range(3)),\n'
                       '                tuple(max(p[a] for p in points) for a in range(3))]\n'
                       '        expected=[[center[a]-size[a]/2 for a in range(3)],\n'
                       '                  [center[a]+size[a]/2 for a in range(3)]]\n'
                       '        if any(not _close(a,b) for ra,rb in zip(actual,expected) for a,b in '
                       'zip(ra,rb)):\n'
                       "            raise RuntimeError(f'Changed room bounds: {name}')\n"
                       '        shell_checks+=1\n'
                       "    lighting_check=verify_lighting(bpy, scene, spec['lighting'])\n"
                       '    camera_error=0.\n'
                       "    for cs in rig['cameras']:\n"
                       "        cam=bpy.data.objects[cs['id']];data=cam.data\n"
                       "        if data.type!='PERSP' or data.sensor_fit!='HORIZONTAL' or data.dof.use_dof:\n"
                       "            raise RuntimeError('Camera does not use the ideal pinhole profile')\n"
                       '        expected=camera_matrix(cs)\n'
                       '        error=max(abs(a-b) for ar,br in zip(cam.matrix_world,expected) for a,b in '
                       'zip(ar,br))\n'
                       '        camera_error=max(camera_error,error)\n'
                       "        if error>2e-6:raise RuntimeError('Room camera is not at its specified "
                       "pose')\n"
                       '        for actual,wanted in '
                       "((data.lens,rig['lens_mm']),(data.sensor_width,rig['sensor_width_mm']),\n"
                       '                '
                       "(data.sensor_height,rig['sensor_height_mm']),(data.shift_x,0.),(data.shift_y,0.),\n"
                       '                '
                       "(data.clip_start,rig['clip_m'][0]),(data.clip_end,rig['clip_m'][1])):\n"
                       "            if not _close(actual,wanted):raise RuntimeError('Room camera intrinsics "
                       "changed')\n"
                       '    # The exporter uses an inspector-specific render size. Temporarily select the\n'
                       '    # declared sensor resolution for this projection audit, then restore it.\n'
                       '    old=(scene.render.resolution_x,scene.render.resolution_y,scene.frame_current)\n'
                       "    scene.render.resolution_x,scene.render.resolution_y=rig['resolution']\n"
                       "    w,h=rig['resolution'];body=make_dancer();max_error=0.;count=0\n"
                       '    try:\n'
                       "        for ordinal,frame in enumerate(clip['frames'],1):\n"
                       "            scene.frame_set(frame['frame']);bpy.context.view_layer.update()\n"
                       "            for person in frame['people']:\n"
                       '                '
                       "points,_=body.forward(person['local_rotations'],person['root_position'])\n"
                       "                for cs in rig['cameras']:\n"
                       "                    cam=bpy.data.objects[cs['id']]\n"
                       '                    for point in points.values():\n'
                       '                        u,v,depth=project(point,cs,rig)\n'
                       '                        native=world_to_camera_view(scene,cam,Vector(point))\n'
                       '                        error=math.hypot(u-native.x*w,v-(1-native.y)*h)\n'
                       '                        if not math.isfinite(error) or error>0.002:\n'
                       "                            raise RuntimeError(f'Perspective projection differs by "
                       "{error} px')\n"
                       '                        max_error=max(max_error,error);count+=1\n'
                       "            if ordinal==1 or ordinal%12==0 or ordinal==len(clip['frames']):\n"
                       "                print(f'BOX_STAGE_CAMERA_CHECK "
                       '{ordinal}/{len(clip["frames"])}\',flush=True)\n'
                       '    finally:\n'
                       '        scene.render.resolution_x,scene.render.resolution_y=old[:2]\n'
                       '        scene.frame_set(old[2]);bpy.context.view_layer.update()\n'
                       '    return '
                       "{'status':'BOX_STAGE_NATIVE_VERIFIED','room_surfaces_checked':shell_checks,\n"
                       "            'room_lights_checked':lighting_check['light_count'],\n"
                       '            '
                       "'lighting_check':lighting_check,'maximum_camera_pose_component_error':camera_error,\n"
                       '            '
                       "'perspective_projection_checks':count,'maximum_projection_error_px':max_error,\n"
                       "            'projection_tolerance_px':0.002,\n"
                       "            'limitations':['Native geometry/settings checked, not a rendered "
                       "illumination experiment',\n"
                       "                           'No perspective capture labels or training samples "
                       "exported']}\n",
 'tests/test_stage_lighting.py': '"""Pure controls and study contracts; no native Blender rendering occurs '
                                 'here."""\n'
                                 'import ast\n'
                                 'import copy\n'
                                 'import hashlib\n'
                                 'import math\n'
                                 'from pathlib import Path\n'
                                 'import struct\n'
                                 'import sys\n'
                                 'import tempfile\n'
                                 'import unittest\n'
                                 'import zlib\n'
                                 'ROOT=Path(__file__).resolve().parents[1]\n'
                                 "sys.path.insert(0,str(ROOT/'src'))\n"
                                 'import box_stage as stage\n'
                                 'from stage_lighting import PRESETS, CEILING_POSITIONS, lighting_spec, '
                                 'validate_lighting\n'
                                 'from lighting_study import variants, fixed_source, verify_provenance, '
                                 'owned_path, png_header\n'
                                 '\n'
                                 'class LightingTests(unittest.TestCase):\n'
                                 '    def test_neutral_matches_historical_source(self):\n'
                                 '        '
                                 "self.assertEqual(lighting_spec(),{'profile':'neutral_area_lights.v1',\n"
                                 '            '
                                 "'engine':'BLENDER_EEVEE','world_strength':0.08,'area_power_w':1000.,\n"
                                 "            'area_size_m':4.,'positions_m':[[-4.,-2.5,3.8],[-4.,2.5,3.8],\n"
                                 '                                         [4.,-2.5,3.8],[4.,2.5,3.8]]})\n'
                                 '        self.assertEqual(stage.digest(stage.stage_spec()),\n'
                                 '                         '
                                 "'94c9a4b1acc9d2365fcf8ba22ce3562f60f8b8585383589ead8c8adfb6b2857f')\n"
                                 '\n'
                                 '    def test_named_presets_use_one_explicit_shape(self):\n'
                                 '        for p in PRESETS:\n'
                                 '            a=lighting_spec(p)\n'
                                 '            self.assertIs(validate_lighting(a),a)\n'
                                 '            self.assertEqual(set(a),set(lighting_spec()))\n'
                                 '\n'
                                 '    def test_emitter_size_comparison_is_single_variable(self):\n'
                                 '        '
                                 "soft=lighting_spec('single_soft');small=lighting_spec('single_small')\n"
                                 '        self.assertEqual({k for k in soft if '
                                 "soft[k]!=small[k]},{'area_size_m'})\n"
                                 "        self.assertEqual(soft['positions_m'],[[4.,2.5,3.8]])\n"
                                 "        self.assertEqual(small['area_size_m'],0.25)\n"
                                 '\n'
                                 '    def test_factory_copies_are_independent(self):\n'
                                 "        a=lighting_spec();a['positions_m'][0][0]=999\n"
                                 "        self.assertEqual(lighting_spec()['positions_m'][0][0],-4)\n"
                                 '\n'
                                 '    def test_unknown_preset_rejected(self):\n'
                                 "        for name in ('random','',None,123):\n"
                                 '            with '
                                 'self.subTest(name=name),self.assertRaises(ValueError):lighting_spec(name)\n'
                                 '\n'
                                 '    def test_numeric_boundaries_accepted(self):\n'
                                 "        for k,values in {'area_power_w':(0,10000),'area_size_m':(.05,4),\n"
                                 "                         'world_strength':(0,1)}.items():\n"
                                 '            for x in values:\n'
                                 '                a=lighting_spec();a[k]=x;validate_lighting(a)\n'
                                 '\n'
                                 '    def test_invalid_numeric_parameters_rejected(self):\n'
                                 "        for key in ('area_power_w','area_size_m','world_strength'):\n"
                                 '            for x in '
                                 "(math.nan,math.inf,-math.inf,True,False,'1',None,[],{}):\n"
                                 '                a=lighting_spec();a[key]=x\n'
                                 '                with '
                                 'self.subTest(key=key,x=x),self.assertRaises(ValueError):validate_lighting(a)\n'
                                 '        for k,x in '
                                 "(('area_power_w',-1),('area_power_w',10001),('area_size_m',0),\n"
                                 '                    '
                                 "('area_size_m',4.01),('world_strength',-0.01),('world_strength',1.01)):\n"
                                 '            a=lighting_spec();a[k]=x\n'
                                 '            with '
                                 'self.subTest(key=k,x=x),self.assertRaises(ValueError):validate_lighting(a)\n'
                                 '\n'
                                 '    def test_missing_or_unknown_fields_rejected(self):\n'
                                 '        for k in lighting_spec():\n'
                                 '            a=lighting_spec();del a[k]\n'
                                 '            with '
                                 'self.subTest(key=k),self.assertRaises(ValueError):validate_lighting(a)\n'
                                 "        a=lighting_spec();a['randomize']=True\n"
                                 '        with self.assertRaises(ValueError):validate_lighting(a)\n'
                                 '        for a in (None,[],3):\n'
                                 '            with self.assertRaises(ValueError):validate_lighting(a)\n'
                                 '\n'
                                 '    def test_engine_and_profile_cannot_silently_change(self):\n'
                                 "        for k in ('engine','profile'):\n"
                                 "            a=lighting_spec();a[k]='different'\n"
                                 '            with self.assertRaises(ValueError):validate_lighting(a)\n'
                                 '\n'
                                 '    def test_duplicate_missing_or_excess_lights_rejected(self):\n'
                                 '        for value in ([],[list(CEILING_POSITIONS[0])]*2,\n'
                                 "                      [list(CEILING_POSITIONS[0])]*5,None,'lights'):\n"
                                 "            a=lighting_spec();a['positions_m']=value\n"
                                 '            with self.assertRaises(ValueError):validate_lighting(a)\n'
                                 '\n'
                                 '    def test_position_and_vector_contract(self):\n'
                                 '        for value in ([4,2.5,3.7],[40,2.5,3.8],[4,2.5],[4,2.5,math.nan],\n'
                                 "                      ['4',2.5,3.8],None,(4,2.5,3.8)):\n"
                                 "            a=lighting_spec();a['positions_m']=[value]\n"
                                 '            with '
                                 'self.subTest(value=value),self.assertRaises(ValueError):validate_lighting(a)\n'
                                 '\n'
                                 '    def test_any_distinct_subset_of_ceiling_fixtures(self):\n'
                                 '        import itertools\n'
                                 '        for n in range(1,5):\n'
                                 '            for subset in itertools.combinations(CEILING_POSITIONS,n):\n'
                                 "                a=lighting_spec();a['positions_m']=[list(p) for p in "
                                 'subset]\n'
                                 '                validate_lighting(a)\n'
                                 '\n'
                                 '    def test_custom_numeric_controls_are_explicit_source(self):\n'
                                 '        '
                                 "a=stage.stage_spec('single_small');a['lighting']['area_power_w']=420\n"
                                 '        '
                                 "a['lighting']['area_size_m']=1.2;a['lighting']['world_strength']=0.03\n"
                                 '        stage.validate_stage(a)\n'
                                 '\n'
                                 '    def test_lighting_does_not_relax_camera_contract(self):\n'
                                 '        '
                                 "a=stage.stage_spec('single_small');a['capture_rig']['cameras'][0]['location_m'][0]+=.01\n"
                                 '        with self.assertRaises(ValueError):stage.validate_stage(a)\n'
                                 "        a=stage.stage_spec('single_soft');a['room']['interior_m'][0]=20\n"
                                 '        with self.assertRaises(ValueError):stage.validate_stage(a)\n'
                                 '\n'
                                 '    def test_unknown_top_level_fields_still_rejected(self):\n'
                                 "        a=stage.stage_spec();a['randomize']=True\n"
                                 '        with self.assertRaises(ValueError):stage.validate_stage(a)\n'
                                 "        a=stage.stage_spec();a.pop('lighting')\n"
                                 '        with self.assertRaises(ValueError):stage.validate_stage(a)\n'
                                 '\n'
                                 '    def '
                                 'test_every_count_and_phase_has_exact_invariant_motion_and_rig(self):\n'
                                 '        # Equality of all source values is stronger than rerunning '
                                 'geometry on\n'
                                 '        # identical motion under each preset. Existing StageTests still '
                                 'retain\n'
                                 '        # their twenty full 96-frame geometric tests, without any '
                                 'modification.\n'
                                 '        for n in range(1,11):\n'
                                 "            for choreography in ('unison','staggered'):\n"
                                 '                base=stage.build_clip(n,choreography)\n'
                                 '                for preset,c in variants(base).items():\n'
                                 '                    with '
                                 'self.subTest(n=n,choreography=choreography,preset=preset):\n'
                                 '                        '
                                 'self.assertEqual(fixed_source(c),fixed_source(base))\n'
                                 "                        stage.validate_stage(c['stage'])\n"
                                 '\n'
                                 '    def test_analysis_accepts_new_lighting_without_changing_motion(self):\n'
                                 "        for preset in ('single_soft','single_small'):\n"
                                 "            c=stage.build_clip(1,'unison',preset)\n"
                                 '            r=stage.analyze_clip(c)\n'
                                 "            self.assertEqual(r['person_states_checked'],96)\n"
                                 "            self.assertLess(r['maximum_material_anchor_drift_m'],1e-12)\n"
                                 '\n'
                                 '    def test_variants_preserve_source_and_do_not_alias(self):\n'
                                 '        c=stage.build_clip(3);old=copy.deepcopy(c);v=variants(c)\n'
                                 '        self.assertEqual(c,old)\n'
                                 '        for x in '
                                 'v.values():self.assertEqual(fixed_source(x),fixed_source(c))\n'
                                 '        '
                                 "v['single_small']['frames'][0]['people'][0]['root_position'][2]=999\n"
                                 '        self.assertEqual(c,old)\n'
                                 '        '
                                 "self.assertNotEqual(v['neutral']['frames'],v['single_small']['frames'])\n"
                                 '\n'
                                 '    def test_preset_order_and_determinism(self):\n'
                                 '        c=stage.build_clip(1)\n'
                                 '        self.assertEqual(tuple(variants(c)),PRESETS)\n'
                                 '        self.assertEqual(variants(c),variants(c))\n'
                                 '\n'
                                 '    def fixture_report(self):\n'
                                 '        return '
                                 "{'schema':'dancemotion.inspection_scene.v1','status':'INSPECTION_SCENE_VERIFIED',\n"
                                 '            '
                                 "'verified_after_native_file_reopen':True,'source_sha256':'source','blend_sha256':'blend',\n"
                                 '            '
                                 "'box_stage':{'native_checks':{'status':'BOX_STAGE_NATIVE_VERIFIED'}}}\n"
                                 '\n'
                                 '    def test_provenance_accepts_completed_matching_evidence(self):\n'
                                 "        verify_provenance(self.fixture_report(),'source','blend')\n"
                                 '\n'
                                 '    def test_provenance_rejects_missing_evidence(self):\n'
                                 '        for key in self.fixture_report():\n'
                                 '            r=self.fixture_report();del r[key]\n'
                                 '            with '
                                 "self.subTest(key=key),self.assertRaises(ValueError):verify_provenance(r,'source','blend')\n"
                                 '        '
                                 "r=self.fixture_report();r['verified_after_native_file_reopen']='true'\n"
                                 '        with '
                                 "self.assertRaises(ValueError):verify_provenance(r,'source','blend')\n"
                                 '\n'
                                 '    def test_provenance_rejects_modified_native_file_or_source(self):\n'
                                 "        for source,blend in (('changed','blend'),('source','changed')):\n"
                                 '            with '
                                 'self.assertRaises(ValueError):verify_provenance(self.fixture_report(),source,blend)\n'
                                 '\n'
                                 '    def test_owned_paths_reject_escape_and_symlinks(self):\n'
                                 '        with tempfile.TemporaryDirectory() as td:\n'
                                 '            root=Path(td)\n'
                                 "            self.assertEqual(owned_path('data/foo',root),root/'data/foo')\n"
                                 "            for p in ('/tmp/x','../x','data/../../x'):\n"
                                 '                with self.assertRaises(ValueError):owned_path(p,root)\n'
                                 "            (root/'data').symlink_to('/tmp',target_is_directory=True)\n"
                                 '            with '
                                 "self.assertRaises(ValueError):owned_path('data/foo',root)\n"
                                 '\n'
                                 '    def png(self,width=2,height=1):\n'
                                 '        def chunk(t,data):return '
                                 "struct.pack('>I',len(data))+t+data+struct.pack('>I',zlib.crc32(t+data))\n"
                                 '        return '
                                 "(b'\\x89PNG\\r\\n\\x1a\\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))\n"
                                 '                '
                                 "+chunk(b'IDAT',zlib.compress(b'\\x00'+b'\\xff\\x00\\x00'*width))+chunk(b'IEND',b''))\n"
                                 '\n'
                                 '    def test_image_header_and_digest(self):\n'
                                 '        with tempfile.TemporaryDirectory() as td:\n'
                                 '            '
                                 "p=Path(td)/'a.png';p.write_bytes(self.png());v=png_header(p,(2,1))\n"
                                 '            '
                                 "self.assertEqual(v['sha256'],hashlib.sha256(p.read_bytes()).hexdigest())\n"
                                 "            self.assertEqual(v['bytes'],p.stat().st_size)\n"
                                 '            with self.assertRaises(ValueError):png_header(p,(1280,720))\n'
                                 "            p.write_bytes(b'invalid')\n"
                                 '            with self.assertRaises(ValueError):png_header(p,(2,1))\n'
                                 '\n'
                                 '    def '
                                 'test_preview_reuses_shared_lighting_adapter_not_another_scene(self):\n'
                                 '        '
                                 "text=(ROOT/'src/lighting_study.py').read_text();tree=ast.parse(text)\n"
                                 '        calls=[n.func for n in ast.walk(tree) if isinstance(n,ast.Call)]\n'
                                 '        self.assertTrue(any(isinstance(f,ast.Name) and '
                                 "f.id=='apply_lighting' for f in calls))\n"
                                 "        for forbidden in ('save_as_mainfile','primitive_cube_add','def "
                                 "make_actor','def set_actor',\n"
                                 "                          'bake_samples(', 'keyframe_insert(', 'import "
                                 "torch', 'shape_key_add('):\n"
                                 '            self.assertNotIn(forbidden,text)\n'
                                 '\n'
                                 '    def test_world_adapter_avoids_deprecated_use_nodes(self):\n'
                                 "        tree=ast.parse((ROOT/'src/stage_scene.py').read_text())\n"
                                 '        for function in (n for n in tree.body if '
                                 'isinstance(n,ast.FunctionDef)\n'
                                 '                         and n.name in '
                                 "('apply_lighting','verify_lighting')):\n"
                                 '            self.assertFalse(any(isinstance(n,ast.Attribute) and '
                                 "n.attr=='use_nodes'\n"
                                 '                                 for n in ast.walk(function)))\n'
                                 '\n'
                                 "if __name__=='__main__':unittest.main()\n"}

MODIFIED = {'src/inspection_scene.py', 'src/box_stage.py', 'src/stage_scene.py'}
TESTS = ('test_scene_contract.py', 'test_inspection_scene.py', 'test_box_stage.py', 'test_stage_lighting.py')

def digest(data):
    return hashlib.sha256(data).hexdigest()


def path_in(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid project-relative path")
    path = root / relative
    for component in (path, *path.parents):
        if component == root:
            break
        if component.is_symlink():
            raise ValueError(f"Refusing symlink: {component}")
    path.resolve().relative_to(root)
    return path


def inspect(root):
    installed = all(path_in(root,n).is_file() and
                    path_in(root,n).read_bytes() == text.encode()
                    for n,text in PAYLOAD.items())
    for name, sha in BASELINE.items():
        path = path_in(root,name)
        expected = digest(PAYLOAD[name].encode()) if installed and name in MODIFIED else sha
        if not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError(f"Source differs from the captured checkpoint: {name}. No files installed.")
    if not installed:
        for name in set(PAYLOAD) - MODIFIED:
            if path_in(root,name).exists():
                raise ValueError(f"Destination already exists: {name}. No files installed.")
    return installed


def preflight(root):
    with tempfile.TemporaryDirectory(prefix="dancemotion-lighting-preflight-") as td:
        stage = Path(td)
        for name in BASELINE:
            target = stage/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(path_in(root,name).read_bytes())
        for name,text in PAYLOAD.items():
            target = stage/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(text)
            if name.endswith(".py"):
                compile(text,name,"exec")
        for name in TESTS:
            print("Preflight:",name,flush=True)
            subprocess.run([sys.executable,str(stage/"tests"/name)],cwd=stage,
                           check=True,timeout=480)
    print(f"STEP32_LIGHTING_PREFLIGHT_PASS ({len(TESTS)} test scripts; no Blender execution)",flush=True)


def publish(path, data, replace=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp = tempfile.mkstemp(prefix=path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(tmp,path)
        else:
            os.link(tmp,path)  # Create only; never overwrite a newly occupied path.
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    root=Path.cwd().resolve()
    print("Project:",root,flush=True)
    already=inspect(root)
    for name in PAYLOAD:
        print(("Replace: " if name in MODIFIED else "Add: ")+name,flush=True)
    preflight(root)
    if args.check:
        print("STEP32_LIGHTING_CHECKED: project files unchanged")
        return
    if already:
        print("STEP32_LIGHTING_ALREADY_INSTALLED")
        return
    if inspect(root):
        raise RuntimeError("Installation state changed during preflight")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup=path_in(root,f"data/source_backups/step32-lighting-{stamp}")
    backup.mkdir(parents=True,exist_ok=False)
    old={name:path_in(root,name).read_bytes() for name in MODIFIED}
    for name,data in old.items():
        target=backup/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
    receipt={"status":"prepared", "modified":sorted(MODIFIED),
             "old_sha256":{n:digest(v) for n,v in old.items()},
             "new_sha256":{n:digest(t.encode()) for n,t in PAYLOAD.items()},
             "native_blender_tests":"not_run_by_installer"}
    (backup/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
    written=[]
    try:
        for name,text in PAYLOAD.items():
            path=path_in(root,name)
            if name in MODIFIED:
                if path.read_bytes()!=old[name]:
                    raise RuntimeError(f"Concurrent source change: {name}")
            elif path.exists():
                raise RuntimeError(f"Concurrent file creation: {name}")
            publish(path,text.encode(),replace=name in MODIFIED)
            written.append(name)
            print("Installed:",name,flush=True)
        receipt["status"]="installed"
        (backup/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
    except BaseException:
        conflicts=[]
        for name in reversed(written):
            try:
                path=path_in(root,name)
                if not path.is_file() or path.read_bytes()!=PAYLOAD[name].encode():
                    conflicts.append(name)
                    continue
                if name in old:
                    publish(path,old[name],replace=True)
                else:
                    path.unlink()
            except Exception:
                conflicts.append(name)
        receipt["status"]="failed"
        receipt["rollback_conflicts"]=conflicts
        (backup/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print("Installation failed; checkpoint:",backup,file=sys.stderr)
        if conflicts:
            print("Later changes preserved; inspect:",conflicts,file=sys.stderr)
        raise
    print("Checkpoint:",backup)
    print("STEP32_LIGHTING_INSTALLED")
    print("Next: run src/lighting_study.py with Blender; read docs/step32_lighting.md. No model trained.")


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as error:
        print("STEP32_LIGHTING_STOP:",error,file=sys.stderr)
        sys.exit(1)
