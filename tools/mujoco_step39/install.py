#!/usr/bin/env python3
"""Install Step 39's recorded-motion boundary into the existing scene exporter.

Run from the DanceMotion project with --check or --apply. This installer performs
no simulation, Blender run, dependency installation, network or rendering.
Two source replacements are backed up; other payloads are additions. Unchanged
inherited tests are staged and run before any project source is replaced.
No concurrent writers. Rollback is guarded best-effort, not a transaction.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

BASELINE = {'src/body_geometry.py': 'e6daed22fdc1c696c3cf8b3c4c7ce9853815d38ed18f7667e34f5a34ba34b8a4',
 'src/box_stage.py': '86a3b4c97ce3eadb040891f0a0fdeeca0ae99ab0faeab25fccb42c28aa295ee4',
 'src/camera_geometry.py': '25741bf58797f17d425ae28819b319c13bfef8a71bd8986cb88def8bdf5c999f',
 'src/contact.py': 'df91ce02f8ae1041d8b3b9412d5691091107b0435831dd31c2f946ad562b8fe1',
 'src/first_surface.py': '61aafdafe8dcbda3c900fd6700ffb7e11d77a373ab0123c560470a64b3e4a95c',
 'src/foot_states.py': '5c09c6ad0699f3a9fc2a7e84dd95b969c723e6b60d5234870f2c5cdb55363e45',
 'src/inspection_scene.py': 'af54badbb791cd07286108ac77fcfcff33ee17d5eb56d11dabc32ae077547f3f',
 'src/kinematics.py': '79be92e3f0080e7178fafc04d4e8864f99c0117138dbb3ac25090f93466551ec',
 'src/make_occlusion_sequence.py': '8503a8ee2bae466200053bd2bc4973ddabdee212f4dae11755a00e5200d2c5de',
 'src/make_pose_scene.py': '5a6cf29964a7e16251b7123ae6c226d54aacb98c85567c22c1760b36de66e508',
 'src/make_releve_sequence.py': '4fe9e39f0dfee1ff8ca2c2e5db443b0c61f871482921b75f165030888c4f327f',
 'src/mesh_rays.py': '50f36b7d28ede2ade976bfce79e7100ad7f6d177cb743699a263f2fa8b6b6b05',
 'src/primitive_transforms.py': '0d647eb8483680997518635b9c1dbaede3dbee80e8a48c99ba304ebcad52407a',
 'src/render_scene.py': '2a2d675c1aa6284a8ed1912a623e0fc6d34558464baffc6d637b9980891cd9c4',
 'src/scene_contract.py': '64340aad14c1c202198ec0832fb30c40ffbe6d48b302e6eaa4baf9a81bea3bcd',
 'src/shoe_geometry.py': '7bdb35f0b74764fc93c92417538c129f668827ea810d98977373a7ecf84eb20f',
 'src/stage_lighting.py': '012c1ed99e9822470927c7bbdb5272162ce2a8137752b563b5e284e98a6f70f1',
 'src/stage_scene.py': 'cecf66813e29e13c3f1d73dd6e170c9329cff4ebbb0aa62dfd0e6913897599a1',
 'src/surface_geometry.py': 'bbebd57c0d2096125cf89f333459ab877c63ced130c97490686740c1e96378be',
 'src/upper_phrase.py': 'b2d41f920e9043f94d309bb109a3453b5ee90c8b0f69c51b04717050f56a47e7',
 'src/view_inspection.py': '92cdfb05154f950191e5fd094f7bf21d078e22c3140344366bdfbedd174f938e',
 'tests/test_box_stage.py': 'a1e1b5e049e9966b197bc3fe34017d2e82531f75d033de1349b3c3667b2b5080',
 'tests/test_inspection_scene.py': '770e017bf6b8ac13c88194aff067911062ec2e7d783099527de8e7dfd2b37d1a',
 'tests/test_inspection_viewports.py': '3cd59c2ed1b4530205b01fe1b9bf5774e50fb3c7b8d06869c15ec94f77ea9f75',
 'tests/test_scene_contract.py': '9f6efe959d1ac5d99877766bb8904668c2763b675dbcfe8a81d4687659382ea3',
 'tests/test_upper_phrase.py': 'a93eb9479e788f3531ee8c96314003f74c3ae4a00be85521454c2dc0e357546a'}

MODIFIED = {'src/inspection_scene.py', 'src/box_stage.py'}

TESTS = ['test_scene_contract.py', 'test_inspection_scene.py', 'test_inspection_viewports.py', 'test_box_stage.py', 'test_upper_phrase.py', 'test_recorded_motion.py']

PAYLOAD = {'docs/step39_recorded_motion.md': '# DanceMotion Step 39 — recorded physics into the existing Blender room\n'
                                   '\n'
                                   '## Intended result\n'
                                   '\n'
                                   'One dancer in the existing box room replays the **actual** Step 38 arm '
                                   'movement.\n'
                                   'The room, four fixed perspective camera definitions, lighting, body '
                                   'geometry,\n'
                                   'shoe function and movable inspector use the existing implementation. No '
                                   'engine\n'
                                   'is stepped and no authored target is substituted for the recorded '
                                   'state.\n'
                                   '\n'
                                   'The default source is `data/mujoco_step38/report.json`, trial\n'
                                   '`arm_motion_1000hz`. The recording contains 1,201 states at 100 Hz, '
                                   'including the\n'
                                   'initial state at zero and the endpoint at 12 seconds. The 2,000 Hz '
                                   "simulation's\n"
                                   'canonical recording is also supported and has the same 100 Hz recording '
                                   'clock.\n'
                                   'Neither file contains every native integration state or the dense force '
                                   'traces.\n'
                                   '\n'
                                   '## Run\n'
                                   '\n'
                                   'Extract the package into a NEW `tools/mujoco_step39` directory, then '
                                   'from the\n'
                                   'project root run:\n'
                                   '\n'
                                   '```bash\n'
                                   'bash tools/mujoco_step39/run.sh 2>&1 | tee data/mujoco_step39_setup.log\n'
                                   '```\n'
                                   '\n'
                                   'The script performs three explicit stages:\n'
                                   '\n'
                                   '1. Install the guarded source update after pure-Python preflight tests.\n'
                                   '2. Import the hash-bound actual recording into '
                                   '`data/physics_step39.json` and\n'
                                   '   write `data/physics_step39_import_report.json`.\n'
                                   '3. Use the existing inspection exporter to bake, save, reopen and '
                                   'verify\n'
                                   '   `scenes/physics_step39_inspection.blend`. Its report is\n'
                                   '   `data/physics_step39_inspection_report.json`.\n'
                                   '\n'
                                   'No Python dependencies, MuJoCo, Blender, model weights or system '
                                   'packages are\n'
                                   'installed. No simulation is rerun. The old recordings/scenes/reports are '
                                   'not\n'
                                   'modified. Input/output folders and source backups must not be symlinks. '
                                   'Run only\n'
                                   'one writer at a time. On interruption retain partial outputs and the '
                                   'log; a\n'
                                   'success marker/report is not produced for an incomplete native '
                                   'verification.\n'
                                   '\n'
                                   'Successful progress includes:\n'
                                   '\n'
                                   '```text\n'
                                   'STEP39_RECORDED_MOTION_INSTALLED\n'
                                   'RECORDED_MOTION_SOURCE_VERIFIED\n'
                                   'INSPECTION_BAKE ...\n'
                                   'INSPECTION_SAVE_AND_REOPEN\n'
                                   'INSPECTION_READBACK_CHECK ...\n'
                                   'INSPECTION_VIEWPORT_PREFERENCE_VERIFIED RENDERED\n'
                                   'BOX_STAGE_NATIVE_VERIFIED\n'
                                   'RECORDED_MOTION_READBACK_SOURCE_VERIFIED\n'
                                   'INSPECTION_SCENE_VERIFIED\n'
                                   '```\n'
                                   '\n'
                                   '`Loaded viewport modes: SOLID` during batch readback is expected with '
                                   'the existing\n'
                                   'Blender 5.0.1 loader boundary. Open the result with the **existing '
                                   'explicit viewer**:\n'
                                   '\n'
                                   '```bash\n'
                                   'blender --disable-autoexec scenes/physics_step39_inspection.blend \\\n'
                                   '  --python src/view_inspection.py\n'
                                   '```\n'
                                   '\n'
                                   'That viewer activates Rendered mode after loading; it does not save the '
                                   'file.\n'
                                   '\n'
                                   '## Timeline and source fidelity\n'
                                   '\n'
                                   'All 1,201 recorded person states are copied exactly: the ID, root '
                                   'position,\n'
                                   '32 parent-relative quaternion values, and original floating-point '
                                   'timestamps.\n'
                                   'There is no normalizing/replacing quaternion data, root relocation into '
                                   'a\n'
                                   'choreography slot, floor alignment, smoothing, decimation or target '
                                   'regeneration.\n'
                                   "The renderer's established FK interprets the rotations in its ordinary "
                                   'way.\n'
                                   '\n'
                                   'Frame 1 maps to time 0. Frame 1201 maps to time 12 at a 100 Hz '
                                   'inspection clock.\n'
                                   'Frame timestamps retain the recorded float values in the JSON. Their '
                                   'difference\n'
                                   'from the integer sample grid must be <= 1e-8 seconds; actual returned '
                                   'files have\n'
                                   'only accumulation-roundoff differences. Missing samples or irregular '
                                   'timing are\n'
                                   'rejected, not filled or silently resampled. This is an explicit input '
                                   'boundary,\n'
                                   'not a universal importer for arbitrary asynchronous motion.\n'
                                   '\n'
                                   'The two endpoint times span 12 seconds. An eventual N-frame '
                                   'constant-rate video\n'
                                   'would hold each frame for another interval, so 1,201 frames at 100 fps '
                                   'would be\n'
                                   '12.01 seconds long. This step makes no encoded video. Selecting a future '
                                   'sensor\n'
                                   'frame rate or a between-sample interpolation policy is separate work; '
                                   'the\n'
                                   'inspection clock does not change the fixed camera '
                                   'intrinsics/extrinsics.\n'
                                   '\n'
                                   'The Blender file uses the current native sampled-transform and '
                                   'absolute-shape-key\n'
                                   'animation. Exact sample locations are audited after reopening. '
                                   'In-between\n'
                                   'interpolation is only a display preview, not another physics solution or '
                                   'verified\n'
                                   'continuous-time state. Interactive playback may drop frames for '
                                   'wall-clock speed;\n'
                                   'scrub integer frames to inspect individual samples. No guarantee of 100 '
                                   'fps GPU\n'
                                   'throughput is made. This clip is not periodic; the jump at loop restart '
                                   'is not a\n'
                                   'physical impulse or part of the experiment.\n'
                                   '\n'
                                   '## The architectural correction\n'
                                   '\n'
                                   'The previous export path conflated two different contracts:\n'
                                   '\n'
                                   '- Authored planted-foot scenes must meet their declared exact-contact '
                                   'recipe.\n'
                                   '- Recorded observations must match the recording, including '
                                   'imperfections.\n'
                                   '\n'
                                   'The shared geometry measurement reports floor clearance, material-anchor '
                                   'motion,\n'
                                   'room containment and framing. The authored-origin validator still '
                                   'applies the\n'
                                   'original hard-floor and planted-anchor assertions. The recorded-origin '
                                   'validator\n'
                                   'instead reconstructs the source from its receipt and requires exact '
                                   'equality.\n'
                                   'There is no `ignore_penetration` or `fix_feet` option.\n'
                                   '\n'
                                   '`inspection_scene.pose_state` remains the strict hard-floor input check '
                                   'used by\n'
                                   'the legacy orthographic fixture. Both the bake and reopened readback use '
                                   'one\n'
                                   'pure `evaluate_pose` function **after** their source validation. The '
                                   'same scene\n'
                                   'builder, actor setter, shoe math, native bake and geometry auditor serve '
                                   'both\n'
                                   'origins. No second renderer, simulator, runtime callback or embedded '
                                   'Python is\n'
                                   'introduced.\n'
                                   '\n'
                                   'A completed recorded trial that failed its movement criteria may also '
                                   'be\n'
                                   'inspected: its source verdict is retained, not relabeled a physical '
                                   'success.\n'
                                   'Incomplete trials or irregular partial clocks are outside this import '
                                   'profile.\n'
                                   '\n'
                                   '## What is checked\n'
                                   '\n'
                                   'The importer requires the completed Step 38 report and matches the '
                                   'actual gzip\n'
                                   'recording, physical model and source stage against their SHA-256 '
                                   'references. It\n'
                                   'also matches the current canonical FK/body/shoe definitions against '
                                   'those used\n'
                                   'by the experiment. It rejects duplicate JSON keys, nonfinite states, '
                                   'wrong\n'
                                   'identities, missing rotations, changed samples, unsafe paths and '
                                   'inconsistent\n'
                                   'sample counts/endpoints. A report hash is traceability, not external '
                                   'attestation\n'
                                   'that the physical experiment was sound.\n'
                                   '\n'
                                   'The JSON source is read again after serialization and compared to the '
                                   'recording.\n'
                                   'The native exporter validates it before construction and again after '
                                   'readback.\n'
                                   'The Blender audit still uses **1e-6 m** for renderer-versus-canonical '
                                   'geometry;\n'
                                   'that numerical reproduction tolerance is not a physical penetration '
                                   'allowance.\n'
                                   'The existing **0.002 px** perspective projection audit is unchanged. All '
                                   'four\n'
                                   'camera signatures, room surfaces, light settings and inspector '
                                   'independence\n'
                                   'remain checked.\n'
                                   '\n'
                                   "Small negative floor heights are retained. The import report's "
                                   'material-anchor\n'
                                   'movement is measured from the initial sample over the **whole** clip; it '
                                   'is not\n'
                                   'the Step 38 foot-drift statistic measured only after the first '
                                   'half-second. Their\n'
                                   'numbers need not agree. Both describe unchanged source observations.\n'
                                   '\n'
                                   'The model XML is hash-bound but is not compiled or simulated in this '
                                   'step. The\n'
                                   'rendered deforming shoe and the articulated rigid collision sole remain '
                                   'different\n'
                                   'surface representations. Their pre-existing differences are not solved '
                                   'by this\n'
                                   'import. The 100 Hz canonical recording does not include contact forces, '
                                   'so this\n'
                                   'step cannot attach a newly verified force label to each displayed '
                                   'sample.\n'
                                   '\n'
                                   '## Files and preservation\n'
                                   '\n'
                                   'Backed-up replacements:\n'
                                   '\n'
                                   '```text\n'
                                   'src/box_stage.py\n'
                                   'src/inspection_scene.py\n'
                                   '```\n'
                                   '\n'
                                   'Additions:\n'
                                   '\n'
                                   '```text\n'
                                   'src/recorded_motion.py\n'
                                   'tests/test_recorded_motion.py\n'
                                   'docs/step39_recorded_motion.md\n'
                                   '```\n'
                                   '\n'
                                   'Existing tests are unchanged. The installer stages the changes in a '
                                   'temporary\n'
                                   'project and runs the new boundary tests plus the inherited scene, '
                                   'inspection,\n'
                                   'viewport, room and phrase suites. It reports a heartbeat during long '
                                   'tests.\n'
                                   'Nothing is installed after a failed preflight. The installer records '
                                   'exact\n'
                                   'backups and performs best-effort hash-guarded rollback; this is not a '
                                   'multi-file\n'
                                   'atomic transaction, and concurrent writers are not supported.\n'
                                   '\n'
                                   'The accepted authored scene and physics results are never rewritten. '
                                   'Source\n'
                                   'JSON, `.blend`, and report outputs are create-only for normal use; reuse '
                                   'requires\n'
                                   'explicit verification, not an overwrite/rebake disguised as a retry.\n'
                                   '\n'
                                   '## Recovery and alternate complete recording\n'
                                   '\n'
                                   'If a new export saved the `.blend` but failed readback, keep it and its '
                                   'log.\n'
                                   'After diagnosing a genuine verification failure, the existing '
                                   'non-rebuilding\n'
                                   'recovery can use a fresh report name:\n'
                                   '\n'
                                   '```bash\n'
                                   'blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code '
                                   '1 \\\n'
                                   '  --python src/inspection_scene.py -- data/physics_step39.json \\\n'
                                   '  --verify-existing scenes/physics_step39_inspection.blend \\\n'
                                   '  --output-name physics_step39_rechecked --viewport-shading rendered\n'
                                   '```\n'
                                   '\n'
                                   'Do not lower tolerances or edit the source to get a pass. A failed '
                                   'export has no\n'
                                   'new physical result to promote.\n'
                                   '\n'
                                   'For a deliberate comparison later (not required for the first run), '
                                   'import the\n'
                                   'other already-recorded trial using a fresh source/output name:\n'
                                   '\n'
                                   '```bash\n'
                                   'python3 -B src/recorded_motion.py --trial arm_motion_2000hz \\\n'
                                   '  --output-name physics_step39_2000hz\n'
                                   '```\n'
                                   '\n'
                                   'Then use the same inspection exporter and viewer. No alternative '
                                   'rendering path\n'
                                   'or replay integration exists.\n'
                                   '\n'
                                   '## Acceptance and limits\n'
                                   '\n'
                                   'Return the terminal output, both new reports, and your observation of '
                                   'playback.\n'
                                   'A screenshot near the arm-lift hold (frames 501–601) is useful. The '
                                   'native report\n'
                                   'proves sampled reproduction, not visual quality, a calibrated human '
                                   'model,\n'
                                   'physical correctness of every interpolated frame, multi-person dynamics, '
                                   'video\n'
                                   'capture labels or training readiness. The inspector remains excluded '
                                   'from future\n'
                                   'recording-camera annotations.\n'
                                   '\n'
                                   'The assistant validation record distinguishes pure tests, actual '
                                   'supplied-trace\n'
                                   'processing, and native engine execution. Native Blender is not installed '
                                   'in the\n'
                                   'assistant workspace; your command is the native acceptance step.\n',
 'src/box_stage.py': '"""One fixed box-room profile and shared geometry checks for 1--10 people.\n'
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
                     'def compare_prescribed_samples(clip, expected):\n'
                     '    """Recipe equality is distinct from general geometry; old assertions remain."""\n'
                     "    require(clip['motion'] == expected['motion'], 'Motion instance metadata changed')\n"
                     "    require(clip['fps'] == expected['fps'] and len(clip['frames']) == "
                     "len(expected['frames']),\n"
                     "            'Sample clock or frame coverage differs from the motion prescription')\n"
                     "    for frame, ref in zip(clip['frames'],expected['frames']):\n"
                     "        require(frame['frame'] == ref['frame'], 'Changed source sample number')\n"
                     "        actual = {p['id']:p for p in frame['people']}\n"
                     "        reference = {p['id']:p for p in ref['people']}\n"
                     "        require(set(actual) == set(reference), 'Actor identity/count changed across "
                     "samples')\n"
                     '        for pid,p in actual.items():\n'
                     '            target=reference[pid]\n'
                     "            require(math.dist(p['root_position'],target['root_position']) < TOL, "
                     "'Changed prescribed root')\n"
                     "            require(set(p['local_rotations']) == set(target['local_rotations']), "
                     "'Changed motion joints')\n"
                     "            for name,q in p['local_rotations'].items():\n"
                     "                expected_q=target['local_rotations'][name]\n"
                     '                require(min(math.dist(q,expected_q),math.dist(q,[-x for x in '
                     'expected_q])) < TOL,\n'
                     "                        'Changed prescribed joint rotation')\n"
                     "            require(p.get('intent_label') == target.get('intent_label'), 'Changed "
                     "intent label')\n"
                     '\n'
                     '\n'
                     'def measure_geometry(clip):\n'
                     '    """Shared stage geometry: measure floor/anchor motion, require room framing.\n'
                     '\n'
                     '    Geometric observations are not motion intent. Authored planted-foot recipes\n'
                     '    enforce their exact contacts in analyze_clip; recordings enforce exact\n'
                     '    fidelity to their hash-bound samples. Neither origin changes these measures.\n'
                     '    """\n'
                     "    validate_scene(clip);validate_stage(clip.get('stage'))\n"
                     "    ids={p['id'] for p in clip['frames'][0]['people']};count=len(ids)\n"
                     "    require(1 <= count <= 10, 'Room population must be from 1 through 10')\n"
                     "    require([f['frame'] for f in clip['frames']] == "
                     "list(range(1,len(clip['frames'])+1)),\n"
                     "            'Room samples must be complete and consecutive from frame 1')\n"
                     '    rig = make_dancer(); capsules = body_capsules(rig)\n'
                     "    camera_spec = clip['stage']['capture_rig']\n"
                     '    anchors = {}\n'
                     '    minimum_floor = math.inf; drift = 0.; pair_gap = math.inf; wall_gap = math.inf\n'
                     "    margins = {c['id']:math.inf for c in camera_spec['cameras']}\n"
                     '    depth_range = [math.inf,-math.inf]\n'
                     '    comparisons = states = 0\n'
                     "    for frame in clip['frames']:\n"
                     "        require({p['id'] for p in frame['people']} == ids, 'Room population changed')\n"
                     "        actual={p['id']:p for p in frame['people']};boxes=[]\n"
                     '        for pid,p in actual.items():\n'
                     '            positions, rotations = '
                     "rig.forward(p['local_rotations'],p['root_position'])\n"
                     '            surface = evaluate_surface(positions,rotations,capsules)\n'
                     "            minimum_floor = min(minimum_floor,surface['minimum_clearance'])\n"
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
                     "    require(min(margins.values()) > 0.05,'Fixed room cameras do not frame the dancers "
                     "with 5% margin')\n"
                     '    return '
                     "{'status':'BOX_STAGE_GEOMETRY_CHECKED','person_count':count,'source_samples':len(clip['frames']),\n"
                     '            '
                     "'person_states_checked':states,'choreography':clip.get('motion',{}).get('choreography',clip.get('motion',{}).get('arrangement')),\n"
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
                     "            'limitations':['Sampled scene geometry; motion prescription is checked "
                     "separately',\n"
                     "                'Camera containment is not visibility; dancers may obstruct one "
                     "another',\n"
                     "                'No dynamics, balance, self-collision or learned-observer "
                     "assessment',\n"
                     "                'Native room, cameras, playback and GUI remain separate checks']}\n"
                     '\n'
                     '\n'
                     '\n'
                     'def analyze_geometry(clip):\n'
                     '    """Validate authored planted-foot geometry even without recipe comparison.\n'
                     '\n'
                     '    Keep authoring requirements distinct from measurement of recorded outcomes.\n'
                     '    Both origins use measure_geometry; no permissive bypass flag is accepted.\n'
                     '    """\n'
                     '    report = measure_geometry(clip)\n'
                     "    require(report['minimum_active_surface_clearance_m'] >= -TOL, 'Surface penetrates "
                     "the floor')\n"
                     "    require(report['maximum_material_anchor_drift_m'] < TOL, 'Planted material anchors "
                     "moved')\n"
                     "    report['status'] = 'BOX_STAGE_SOURCE_VERIFIED'\n"
                     '    return report\n'
                     '\n'
                     '\n'
                     'def analyze_clip(clip):\n'
                     '    """Declared recipe matching followed by one common scene-geometry audit."""\n'
                     "    validate_scene(clip);validate_stage(clip.get('stage'))\n"
                     "    count=len(clip['frames'][0]['people']);motion=clip.get('motion')\n"
                     "    require(isinstance(motion,dict),'Missing motion prescription')\n"
                     "    model=motion.get('model')\n"
                     "    if model == 'existing_anchored_releve_room_layout.v1':\n"
                     "        expected=build_clip(count,motion.get('choreography'))\n"
                     "    elif model == 'procedural_upper_phrase.v1':\n"
                     '        from upper_phrase import FPS, compile_frames\n'
                     "        expected={'fps':FPS,'motion':motion,'frames':compile_frames(motion)}\n"
                     "    elif model == 'recorded_canonical.v1':\n"
                     '        from recorded_motion import validate_recorded_clip\n'
                     '        recording = validate_recorded_clip(clip, ROOT)\n'
                     '        report = measure_geometry(clip)\n'
                     "        report.update(status='BOX_STAGE_SOURCE_VERIFIED', motion_model=model,\n"
                     '                      recorded_sample_match=True, recording=recording)\n'
                     "        report['limitations'][0] = ('Recorded physical states are reproduced, not "
                     "idealized; floor penetration '\n"
                     "                                    'and material motion remain measurements, not "
                     "repaired poses')\n"
                     "        report['limitations'][2] = 'No new dynamics or contact validity inferred from "
                     "faithful playback'\n"
                     '        return report\n'
                     '    else:\n'
                     "        raise ValueError('Unsupported stage motion model')\n"
                     '    compare_prescribed_samples(clip,expected)\n'
                     '    report=analyze_geometry(clip)\n'
                     "    report['motion_model']=model;report['prescribed_sample_match']=True\n"
                     "    if model == 'existing_anchored_releve_room_layout.v1':\n"
                     "        report['limitations'][0]='Only the inherited anchored releve motion, no "
                     "locomotion or new choreography'\n"
                     '    else:\n'
                     '        from upper_phrase import analyze_phrase\n'
                     "        report['phrase_analysis']=analyze_phrase(clip)\n"
                     "        report['limitations'][0]='Authored upper-body phrase over repeated anchored "
                     "releve; no locomotion or physical validity'\n"
                     "        report['limitations'][2]='No dynamics, balance, whole-body self-collision "
                     "certification or learned-observer assessment'\n"
                     '    return report\n'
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
                            '    else:\n'
                            '        # The legacy orthographic fixture is authored hard-floor kinematics.\n'
                            '        # Stage sources are validated by their declared origin in '
                            'analyze_clip.\n'
                            '        rig = make_dancer()\n'
                            '        capsules = body_capsules(rig)\n'
                            '        for frame in frames:\n'
                            '            for person in frame["people"]:\n'
                            '                pose_state(rig, capsules, person)\n'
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
                            'def evaluate_pose(rig, capsules, person):\n'
                            '    """Measure the canonical state without repairing or imposing motion '
                            'intent."""\n'
                            '    positions, orientations = rig.forward(person["local_rotations"], '
                            'person["root_position"])\n'
                            '    return positions, evaluate_surface(positions, orientations, capsules)\n'
                            '\n'
                            '\n'
                            'def pose_state(rig, capsules, person):\n'
                            '    """Validate an authored hard-floor pose (the legacy orthographic fixture).\n'
                            '\n'
                            '    The bake and readback use the same pure evaluator after source validation.\n'
                            '    A recorded body may penetrate a soft contact surface; its source contract '
                            'is\n'
                            '    fidelity to the recording, not this authored-fixture hard-ground '
                            'assertion.\n'
                            '    """\n'
                            '    positions, surface = evaluate_pose(rig, capsules, person)\n'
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
                            '    """Native camera signature for exact static-camera/readback '
                            'comparisons."""\n'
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
                            '            positions, surface = evaluate_pose(rig, capsules, person)\n'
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
                            '\n'
                            'def _viewport_mode(mode):\n'
                            '    if mode not in ("solid", "rendered"):\n'
                            '        raise ValueError("Viewport shading must be solid or rendered")\n'
                            '    return mode.upper()\n'
                            '\n'
                            '\n'
                            'def _viewport_rows(bpy):\n'
                            '    """Observe active 3D spaces in saved screens; no viewport or scene '
                            'edits."""\n'
                            '    rows = []\n'
                            '    for screen in bpy.data.screens:\n'
                            '        for index, area in enumerate(screen.areas):\n'
                            '            if area.type == "VIEW_3D":\n'
                            '                shading = area.spaces.active.shading\n'
                            '                rows.append({\n'
                            '                    "screen": getattr(screen, "name", "<unnamed>"),\n'
                            '                    "area_index": index,\n'
                            '                    "loaded_mode": shading.type,\n'
                            '                    "scene_lights": bool(shading.use_scene_lights_render),\n'
                            '                    "scene_world": bool(shading.use_scene_world_render),\n'
                            '                    "render_pass": shading.render_pass,\n'
                            '                })\n'
                            '    if not rows:\n'
                            '        raise RuntimeError("No 3D viewport available for inspection")\n'
                            '    return rows\n'
                            '\n'
                            '\n'
                            'def apply_viewport_mode(bpy, mode):\n'
                            '    """Apply a live-session mode explicitly; never change the stored '
                            'preference."""\n'
                            '    wanted = _viewport_mode(mode)\n'
                            '    _viewport_rows(bpy)  # Require an actual view before making any change.\n'
                            '    count = 0\n'
                            '    for screen in bpy.data.screens:\n'
                            '        for area in screen.areas:\n'
                            '            if area.type == "VIEW_3D":\n'
                            '                shading = area.spaces.active.shading\n'
                            '                shading.type = wanted\n'
                            '                shading.use_scene_lights_render = True\n'
                            '                shading.use_scene_world_render = True\n'
                            '                shading.render_pass = "COMBINED"\n'
                            '                count += 1\n'
                            '    return count\n'
                            '\n'
                            '\n'
                            'def configure_viewports(bpy, mode):\n'
                            '    """Record the requested mode and apply it in the current export session.\n'
                            '\n'
                            '    Blender 5.0.1 intentionally loads a saved RENDERED viewport as SOLID.\n'
                            '    The preference survives; activation after load is an explicit viewer '
                            'action.\n'
                            '    No handler, embedded executable text, or automatic load callback is '
                            'installed.\n'
                            '    """\n'
                            '    count = apply_viewport_mode(bpy, mode)\n'
                            '    bpy.context.scene["inspection_viewport_shading"] = _viewport_mode(mode)\n'
                            '    return count\n'
                            '\n'
                            '\n'
                            'def verify_viewports(bpy, mode):\n'
                            '    """Strict LIVE-session check. This is not a .blend round-trip '
                            'assertion."""\n'
                            '    wanted = _viewport_mode(mode)\n'
                            '    if bpy.context.scene.get("inspection_viewport_shading") != wanted:\n'
                            '        raise RuntimeError("Viewport preference differs from the request")\n'
                            '    rows = _viewport_rows(bpy)\n'
                            '    for row in rows:\n'
                            '        if (row["loaded_mode"] != wanted or not row["scene_lights"]\n'
                            '                or not row["scene_world"] or row["render_pass"] != '
                            '"COMBINED"):\n'
                            '            raise RuntimeError(f"Live viewport does not match {wanted}: '
                            '{row}")\n'
                            '    return {"requested_mode": wanted, "live_viewports_checked": len(rows),\n'
                            '            "scene_lights_and_world_enabled_for_rendered_mode": True,\n'
                            '            "verification": "live RNA settings only; not GUI throughput or '
                            'visual acceptance"}\n'
                            '\n'
                            '\n'
                            'def verify_saved_viewport_preference(bpy, mode):\n'
                            '    """Check persisted intent and lighting flags; report, do not repair, live '
                            'mode.\n'
                            '\n'
                            '    A saved preference is configuration data. An active rendered viewport is a\n'
                            "    runtime effect. Blender's file loader deliberately separates these two "
                            'states.\n'
                            '    Geometry verification must not depend on forcing that effect in a batch '
                            'job.\n'
                            '    """\n'
                            '    wanted = _viewport_mode(mode)\n'
                            '    if bpy.context.scene.get("inspection_viewport_shading") != wanted:\n'
                            '        raise RuntimeError("Saved viewport preference differs from the '
                            'request")\n'
                            '    rows = _viewport_rows(bpy)\n'
                            '    for row in rows:\n'
                            '        if (not row["scene_lights"] or not row["scene_world"]\n'
                            '                or row["render_pass"] != "COMBINED"):\n'
                            '            raise RuntimeError(f"Saved scene-lighting controls changed: '
                            '{row}")\n'
                            '    return {"requested_mode": wanted, "saved_viewports_checked": len(rows),\n'
                            '            "loaded_viewports": rows, "live_mode_verified": False,\n'
                            '            "activation": "explicit src/view_inspection.py after loading the '
                            'file",\n'
                            '            "verification": "persisted preference and lighting controls, not '
                            'runtime shading",\n'
                            '            "loader_behavior": "Blender 5.0.1 resets RENDERED to SOLID when '
                            'reading a file"}\n'
                            '\n'
                            '\n'
                            'def file_sha256(path):\n'
                            '    hasher = hashlib.sha256()\n'
                            '    with path.open("rb") as stream:\n'
                            '        for block in iter(lambda: stream.read(1024 * 1024), b""):\n'
                            '            hasher.update(block)\n'
                            '    return hasher.hexdigest()\n'
                            '\n'
                            '\n'
                            'def read_saved_inspection_metadata(scene, plan, source_relative, source_sha, '
                            'is_stage):\n'
                            '    """Validate provenance, clock and captured signatures without constructing '
                            'objects.\n'
                            '\n'
                            '    Stored signatures provide exact round-trip/static-camera checks. They are '
                            'not\n'
                            '    an independent calibration: verify_stage_loaded checks room cameras '
                            'against\n'
                            '    the canonical source, or recovery requires a separate orthographic '
                            'reference.\n'
                            '    """\n'
                            '    if (scene.get("dancemotion_inspection_schema") != SCHEMA\n'
                            '            or scene.get("source_manifest") != source_relative\n'
                            '            or scene.get("source_sha256") != source_sha):\n'
                            '        raise RuntimeError("Saved scene provenance differs from the canonical '
                            'source")\n'
                            '    try:\n'
                            '        frames = json.loads(scene["sample_frames_json"])\n'
                            '        fixed = json.loads(scene["capture_cameras_json"])\n'
                            '    except (KeyError, TypeError, ValueError) as error:\n'
                            '        raise RuntimeError("Saved inspection metadata is missing or malformed") '
                            'from error\n'
                            '    if frames != plan["frames"] or any(type(f) is not int for f in frames):\n'
                            '        raise RuntimeError("Saved source sample numbers differ")\n'
                            '    if (scene.render.fps != plan["fps"] or scene.render.fps_base != 1.0\n'
                            '            or scene.frame_start != plan["frames"][0]\n'
                            '            or scene.frame_end != plan["frames"][-1]):\n'
                            '        raise RuntimeError("Saved animation clock or frame range differs")\n'
                            '    if not isinstance(fixed, dict) or set(fixed) != set(plan["camera_names"]):\n'
                            '        raise RuntimeError("Saved capture camera set differs")\n'
                            '    keys = {"resolution", "matrix_world", "type", "ortho_scale", "lens",\n'
                            '            "sensor_fit", "sensor_width", "sensor_height", "shift", "clip"}\n'
                            '    for name, value in fixed.items():\n'
                            '        if not isinstance(value, dict) or set(value) != keys:\n'
                            '            raise RuntimeError(f"Malformed saved camera signature: {name}")\n'
                            '        if value["type"] != ("PERSP" if is_stage else "ORTHO"):\n'
                            '            raise RuntimeError(f"Saved camera projection type differs: '
                            '{name}")\n'
                            '        if value["sensor_fit"] != "HORIZONTAL":\n'
                            '            raise RuntimeError(f"Unsupported saved camera sensor fit: {name}")\n'
                            '        resolution = value["resolution"]\n'
                            '        if (not isinstance(resolution, list) or len(resolution) != 2\n'
                            '                or any(type(n) is not int or n <= 0 for n in resolution)):\n'
                            '            raise RuntimeError(f"Invalid saved camera resolution: {name}")\n'
                            '        matrix = value["matrix_world"]\n'
                            '        if not isinstance(matrix, list) or len(matrix) != 4:\n'
                            '            raise RuntimeError(f"Invalid saved camera matrix: {name}")\n'
                            '        for row in matrix:\n'
                            '            finite_vector(row, 4, f"{name}.matrix_world")\n'
                            '        finite_vector(value["shift"], 2, f"{name}.shift")\n'
                            '        finite_vector(value["clip"], 2, f"{name}.clip")\n'
                            '        for key in ("ortho_scale", "lens", "sensor_width", "sensor_height"):\n'
                            '            v = value[key]\n'
                            '            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:\n'
                            '                raise RuntimeError(f"Invalid saved camera {key}: {name}")\n'
                            '        if not 0 < value["clip"][0] < value["clip"][1]:\n'
                            '            raise RuntimeError(f"Invalid saved clipping interval: {name}")\n'
                            '    return fixed\n'
                            '\n'
                            '\n'
                            'def existing_scene_path(root, argument):\n'
                            '    """Recovery accepts only an ordinary, existing .blend under '
                            'project/scenes."""\n'
                            '    path = argument.expanduser()\n'
                            '    if not path.is_absolute():\n'
                            '        path = root / path\n'
                            '    # Reject lexical parent traversal and symlinks before resolving them away.\n'
                            '    if ".." in path.parts:\n'
                            '        raise ValueError("Parent traversal is not allowed in '
                            '--verify-existing")\n'
                            '    try:\n'
                            '        relative = path.relative_to(root)\n'
                            '    except ValueError as error:\n'
                            '        raise ValueError("Existing scene must be inside this project") from '
                            'error\n'
                            '    if not relative.parts or relative.parts[0] != "scenes" or path.suffix != '
                            '".blend":\n'
                            '        raise ValueError("Existing scene must be a .blend under '
                            'project/scenes")\n'
                            '    for component in (path, *path.parents):\n'
                            '        if component == root:\n'
                            '            break\n'
                            '        if component.is_symlink():\n'
                            '            raise ValueError(f"Refusing symlink scene path: {component}")\n'
                            '    if not path.is_file():\n'
                            '        raise ValueError(f"Existing scene not found: {path}")\n'
                            '    return path\n'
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
                            '            positions, surface = evaluate_pose(rig, capsules, person)\n'
                            '            try:\n'
                            '                values = audit_actor(actors[person["id"]], positions, surface, '
                            'capsules, depsgraph)\n'
                            '            except RuntimeError as error:\n'
                            '                raise RuntimeError(f"Readback frame={frame[\'frame\']} '
                            'person={person[\'id\']}: {error}") from error\n'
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
                            'Blender 5.0.1 resets Rendered shading to Solid on file load. The requested mode '
                            'is\n'
                            'stored as inspection_viewport_shading, not a promise that Rendered '
                            'auto-starts.\n'
                            'Use the explicit external src/view_inspection.py launcher after opening a '
                            'file,\n'
                            'or manually select the desired shading. No automatic load handler is '
                            'installed.\n'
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
                            '    parser.add_argument("--viewport-shading", choices=(\'solid\',\'rendered\'), '
                            "default='solid',\n"
                            '                        help="Requested inspection mode; activate after load '
                            'with src/view_inspection.py")\n'
                            '    parser.add_argument("--verify-existing", type=Path,\n'
                            '                        help="Recheck a saved project/scenes .blend without '
                            'baking or saving it")\n'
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
                            '    report = owned_path(Path("data") / f"{name}_report.json")\n'
                            '    if report.exists():\n'
                            '        raise ValueError(f"Refusing to overwrite {report}; choose another '
                            '--output-name")\n'
                            '    started = time.perf_counter()\n'
                            '    if args.verify_existing:\n'
                            '        if stage_analysis is None and reference is None:\n'
                            '            raise ValueError("Existing orthographic scenes require '
                            '--reference-observations")\n'
                            '        output = existing_scene_path(ROOT, args.verify_existing)\n'
                            '        before_sha = file_sha256(output)\n'
                            '        print("INSPECTION_VERIFY_EXISTING_NO_BAKE", flush=True)\n'
                            '        bpy.ops.wm.open_mainfile(filepath=str(output), load_ui=True, '
                            'use_scripts=False)\n'
                            '        fixed = read_saved_inspection_metadata(\n'
                            '            bpy.context.scene, plan, source_relative, source_sha, '
                            'stage_analysis is not None)\n'
                            '        camera_error = compare_camera_reference(fixed, reference) if reference '
                            'is not None else None\n'
                            '    else:\n'
                            '        output = owned_path(Path("scenes") / f"{name}.blend")\n'
                            '        if output.exists():\n'
                            '            raise ValueError(f"Refusing to overwrite {output}; choose another '
                            '--output-name")\n'
                            '        built = build_scene(clip)\n'
                            '        bpy.context.view_layer.update()\n'
                            '        fixed = {key: signature(cam, size) for key, (cam, size) in '
                            'built["cameras"].items()}\n'
                            '        camera_error = compare_camera_reference(fixed, reference) if reference '
                            'is not None else None\n'
                            '        bounds = bake_samples(bpy, built, clip, plan)\n'
                            '        add_inspector(bpy, built, bounds)\n'
                            '        configure_viewports(bpy, args.viewport_shading)\n'
                            '        scene = built["scene"]\n'
                            '        scene["dancemotion_inspection_schema"] = SCHEMA\n'
                            '        scene["source_manifest"] = source_relative\n'
                            '        scene["source_sha256"] = source_sha\n'
                            '        scene["capture_cameras_json"] = json.dumps(fixed, sort_keys=True, '
                            'allow_nan=False)\n'
                            '        scene["sample_frames_json"] = json.dumps(plan["frames"])\n'
                            '        notes = bpy.data.texts.new("INSPECTION_README.txt")\n'
                            '        notes.write(README)\n'
                            '        if stage_analysis is not None:\n'
                            '            notes.write("\\nBOX ROOM: 16 x 12 x 4 m interior, four fixed '
                            'perspective cameras.\\n"\n'
                            '                        "Source-defined EEVEE lighting; SOLID is a navigation '
                            'preview.\\n"\n'
                            '                        "The inspector starts inside the closed room; outside '
                            'shows opaque walls.\\n"\n'
                            '                        "Change count or choreography in the canonical source, '
                            'not this export.\\n")\n'
                            '        notes.write(f"\\nRequested inspection mode: '
                            '{args.viewport_shading.upper()}.\\n"\n'
                            '                    "Blender resets Rendered to Solid on file load. Launch with '
                            'the explicit viewer.\\n")\n'
                            '        if stage_analysis is not None and '
                            'stage_analysis.get("recorded_sample_match"):\n'
                            '            notes.write("\\nRECORDED MOTION: person states and source '
                            'timestamps are retained.\\n"\n'
                            '                        "Timeline uses 100 Hz sample indices; frame 1 to 1201 '
                            'spans 12 seconds for Step 38.\\n"\n'
                            '                        "Small floor penetration and sway are NOT '
                            'corrected.\\n"\n'
                            '                        "This is not a periodic loop; the loop restart is not '
                            'simulated motion.\\n")\n'
                            '            # Frame dropping affects interactive throughput, not keyed states '
                            'or\n'
                            '            # sample timing. Playback speed is still an operator check.\n'
                            '            scene.sync_mode = "FRAME_DROP"\n'
                            '        scene.frame_set(plan["frames"][0])\n'
                            '        bpy.context.view_layer.update()\n'
                            '        output.parent.mkdir(parents=True, exist_ok=True)\n'
                            '        if source.read_bytes() != raw:\n'
                            '            raise RuntimeError("Source changed during export")\n'
                            '        print("INSPECTION_SAVE_AND_REOPEN", flush=True)\n'
                            '        bpy.ops.wm.save_as_mainfile(filepath=str(output), '
                            'check_existing=False)\n'
                            '        before_sha = file_sha256(output)\n'
                            '        del built, scene\n'
                            '        bpy.ops.wm.open_mainfile(filepath=str(output), load_ui=True, '
                            'use_scripts=False)\n'
                            '        recorded = read_saved_inspection_metadata(\n'
                            '            bpy.context.scene, plan, source_relative, source_sha, '
                            'stage_analysis is not None)\n'
                            '        if recorded != fixed:\n'
                            '            raise RuntimeError("Saved camera signatures changed during '
                            'export")\n'
                            '    checks = verify_loaded(bpy, clip, plan, fixed, source_sha)\n'
                            '    checks["viewport_preferences"] = verify_saved_viewport_preference(bpy, '
                            'args.viewport_shading)\n'
                            '    print(f"INSPECTION_VIEWPORT_PREFERENCE_VERIFIED '
                            '{args.viewport_shading.upper()}", flush=True)\n'
                            '    print("Loaded viewport modes:", [\n'
                            '        r["loaded_mode"] for r in '
                            'checks["viewport_preferences"]["loaded_viewports"]],\n'
                            '        flush=True)\n'
                            '    if stage_analysis is not None:\n'
                            '        from stage_scene import verify_stage_loaded\n'
                            '        checks["box_stage"] = {"source_analysis": stage_analysis,\n'
                            '                               "native_checks": verify_stage_loaded(bpy, '
                            'clip)}\n'
                            '        print("BOX_STAGE_NATIVE_VERIFIED", flush=True)\n'
                            '        if stage_analysis.get("recorded_sample_match"):\n'
                            '            from recorded_motion import validate_recorded_clip\n'
                            '            checks["recorded_motion"] = validate_recorded_clip(clip, ROOT)\n'
                            '            print("RECORDED_MOTION_READBACK_SOURCE_VERIFIED", flush=True)\n'
                            '    if source.read_bytes() != raw:\n'
                            '        raise RuntimeError("Source changed during readback")\n'
                            '    after_sha = file_sha256(output)\n'
                            '    if after_sha != before_sha:\n'
                            '        raise RuntimeError("Native file changed during readback; no report '
                            'published")\n'
                            '    if report.exists():\n'
                            '        raise ValueError(f"Report appeared during verification: {report}")\n'
                            '    result = {\n'
                            '        "verification_run": "existing_native_readback" if args.verify_existing '
                            'else "export_and_readback",\n'
                            '        "animation_rebuilt": not bool(args.verify_existing),\n'
                            '        "native_file_unchanged_during_readback": True,\n'
                            '        "schema": SCHEMA, "status": "INSPECTION_SCENE_VERIFIED",\n'
                            '        "source_manifest": source_relative, "source_sha256": source_sha,\n'
                            '        "reference_observations_sha256": reference_sha,\n'
                            '        "reference_camera_max_component_error": camera_error,\n'
                            '        "blend_file": str(output.relative_to(ROOT)),\n'
                            '        "blend_sha256": after_sha,\n'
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
                            '            "Source-declared prescribed choreography; no locomotion or '
                            'biomechanical validity established",\n'
                            '            "Inspection camera is privileged and excluded from sensor '
                            'annotations",\n'
                            '            "Between-sample interpolation is a preview, not canonical '
                            'simulation truth",\n'
                            '            "GUI playback smoothness, navigation and scene-light appearance '
                            'require operator inspection",\n'
                            '            "UI locks can be manually overridden; source JSON remains '
                            'authoritative"]\n'
                            '    if "recorded_motion" in checks:\n'
                            '        result["limitations"][3] = ("Playback of recorded MuJoCo states; '
                            'inherited physical-model limitations "\n'
                            '                                     "remain. No new physics or balance '
                            'qualification")\n'
                            '        result["limitations"].extend(checks["recorded_motion"]["limitations"])\n'
                            '    write_json(report, result)\n'
                            '    print("INSPECTION_SCENE_VERIFIED", flush=True)\n'
                            '    print(f"Samples: {len(plan[\'frames\'])} | People: {len(plan[\'ids\'])} | '
                            'Fixed cameras: {len(fixed)} + 1 inspector")\n'
                            '    print("Readback geometry:", checks["geometry_audit"])\n'
                            '    print("Scene:", output)\n'
                            '    print("Report:", report)\n'
                            '    print("Open with explicit live viewport activation (from the project '
                            'root):")\n'
                            '    print(f"blender --disable-autoexec {output.relative_to(ROOT)} --python '
                            'src/view_inspection.py")\n'
                            '    print("GUI throughput, playback and visual acceptance remain operator '
                            'checks.")\n'
                            '\n'
                            '\n'
                            'if __name__ == "__main__":\n'
                            '    main()\n',
 'src/recorded_motion.py': '"""Import recorded canonical states without re-simulation, retargeting or floor '
                           'repair.\n'
                           '\n'
                           'One boundary converts the existing 100 Hz recording envelope into scene.v1.\n'
                           'All person fields and source timestamps are copied exactly; only integer frame\n'
                           'numbers are assigned. The fixed camera room comes from a hash-bound stage '
                           'source.\n'
                           'This is recording fidelity, NOT a new motion/contact qualification.\n'
                           '"""\n'
                           'from __future__ import annotations\n'
                           '\n'
                           'import argparse\n'
                           'import copy\n'
                           'import gzip\n'
                           'import hashlib\n'
                           'import io\n'
                           'import json\n'
                           'import math\n'
                           'import re\n'
                           'from pathlib import Path\n'
                           '\n'
                           'from kinematics import make_dancer\n'
                           'from scene_contract import finite_vector, require_name, validate_scene\n'
                           '\n'
                           'ROOT = Path(__file__).resolve().parents[1]\n'
                           'MODEL = "recorded_canonical.v1"\n'
                           'REPORT_SCHEMA = "dancemotion.bounded_moving_target_experiment.v1"\n'
                           'SAMPLE_RATE_HZ = 100\n'
                           'CLOCK_TOLERANCE_S = 1e-8\n'
                           'MAX_RAW_BYTES = 64 * 1024 * 1024\n'
                           'MAX_SAMPLES = 100000\n'
                           '\n'
                           '\n'
                           'def require(condition, message):\n'
                           '    if not condition:\n'
                           '        raise ValueError(message)\n'
                           '\n'
                           '\n'
                           'def sha256(raw):\n'
                           '    return hashlib.sha256(raw).hexdigest()\n'
                           '\n'
                           '\n'
                           'def strict_json(raw):\n'
                           '    def pairs(items):\n'
                           '        result = {}\n'
                           '        for key, value in items:\n'
                           '            require(key not in result, f"Duplicate JSON key: {key}")\n'
                           '            result[key] = value\n'
                           '        return result\n'
                           '    def constant(value):\n'
                           '        raise ValueError(f"Nonfinite JSON constant: {value}")\n'
                           '    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)\n'
                           '\n'
                           '\n'
                           'def evidence_path(root, relative):\n'
                           '    """Ordinary data files only; inspect symlinks before resolving them '
                           'away."""\n'
                           '    require(isinstance(relative, str) and bool(relative), "Expected a '
                           'project-relative data path")\n'
                           '    path = Path(relative)\n'
                           '    require(not path.is_absolute() and ".." not in path.parts and "\\\\" not in '
                           'relative,\n'
                           '            "Evidence path must stay inside project/data")\n'
                           '    require(len(path.parts) >= 2 and path.parts[0] == "data", "Evidence must be '
                           'under data/")\n'
                           '    root = Path(root).resolve()\n'
                           '    current = root\n'
                           '    for component in path.parts:\n'
                           '        current /= component\n'
                           '        require(not current.is_symlink(), f"Refusing symlink evidence: '
                           '{current}")\n'
                           '    require(current.is_file(), f"Missing ordinary evidence file: {current}")\n'
                           '    return current\n'
                           '\n'
                           '\n'
                           'def read_evidence(root, relative, expected=None):\n'
                           '    path = evidence_path(root, relative)\n'
                           '    require(path.stat().st_size <= MAX_RAW_BYTES, f"Evidence file too large: '
                           '{relative}")\n'
                           '    raw = path.read_bytes()\n'
                           '    digest = sha256(raw)\n'
                           '    if expected is not None:\n'
                           '        require(isinstance(expected, str) and re.fullmatch(r"[a-f0-9]{64}", '
                           'expected) is not None,\n'
                           '                "Malformed expected SHA256")\n'
                           '        require(digest == expected, f"Evidence hash mismatch: {relative}")\n'
                           '    return raw, digest\n'
                           '\n'
                           '\n'
                           'def sibling_file(report_path, basename):\n'
                           '    require(isinstance(basename, str) and bool(basename) and basename not in '
                           '(".", "..")\n'
                           '            and "/" not in basename and "\\\\" not in basename, "Expected an '
                           'ordinary recording filename")\n'
                           '    return str(Path(report_path).parent / basename)\n'
                           '\n'
                           '\n'
                           'def read_recording(raw, trial):\n'
                           '    """Validate completeness; never normalize, clip, fill, resample or '
                           'reorder."""\n'
                           '    count = trial.get("canonical_samples")\n'
                           '    require(type(count) is int and 2 <= count <= MAX_SAMPLES, "Invalid canonical '
                           'sample count")\n'
                           '    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:\n'
                           '        decoded = stream.read(MAX_RAW_BYTES + 1)\n'
                           '    require(len(decoded) <= MAX_RAW_BYTES, "Expanded recording exceeds input '
                           'budget")\n'
                           '    lines = decoded.splitlines()\n'
                           '    require(len(lines) == count and all(line.strip() for line in lines), '
                           '"Missing/extra/blank canonical samples")\n'
                           '    rows = [strict_json(line) for line in lines]\n'
                           '    joints = set(make_dancer().joints)\n'
                           '    pid = None\n'
                           '    clock_error = 0.0\n'
                           '    last_time = -math.inf\n'
                           '    for index, row in enumerate(rows):\n'
                           '        require(isinstance(row, dict) and set(row) == {"time_seconds", '
                           '"person"},\n'
                           '                "Unexpected recording envelope; target fields must not '
                           'masquerade as actual state")\n'
                           '        t = row["time_seconds"]\n'
                           '        require(type(t) in (int, float) and math.isfinite(t) and t > last_time,\n'
                           '                "Recording timestamps must be finite and strictly increasing")\n'
                           '        error = abs(t - index / SAMPLE_RATE_HZ)\n'
                           '        require(error <= CLOCK_TOLERANCE_S,\n'
                           '                "Recording is not complete on the supported 100 Hz clock; no '
                           'automatic resampling")\n'
                           '        clock_error = max(clock_error, error)\n'
                           '        last_time = t\n'
                           '        p = row["person"]\n'
                           '        require(isinstance(p, dict) and set(p) == {"id", "root_position", '
                           '"local_rotations"},\n'
                           '                "Unexpected person state fields")\n'
                           '        require_name(p["id"], "Recorded person ID")\n'
                           '        if pid is None:\n'
                           '            pid = p["id"]\n'
                           '        require(p["id"] == pid, "Recorded identity changed")\n'
                           '        finite_vector(p["root_position"], 3, "Recorded root")\n'
                           '        q = p["local_rotations"]\n'
                           '        require(isinstance(q, dict) and set(q) == joints, "Recording must '
                           'contain all 32 canonical rotations")\n'
                           '        for name, value in q.items():\n'
                           '            finite_vector(value, 4, f"Recorded rotation {name}")\n'
                           '            require(abs(math.hypot(*value) - 1.0) < 1e-8,\n'
                           '                    f"Nonunit recorded rotation: {name}; refusing to silently '
                           'normalize the source")\n'
                           '    duration = trial.get("duration_s")\n'
                           '    require(type(duration) in (int, float) and math.isfinite(duration)\n'
                           '            and abs(duration - rows[-1]["time_seconds"]) <= CLOCK_TOLERANCE_S,\n'
                           '            "Recording endpoint disagrees with trial duration")\n'
                           '    require(rows[-1]["person"] == trial.get("final_canonical_state"), "Final '
                           'recorded state differs from report")\n'
                           '    require(rows[0]["person"]["root_position"][2] == '
                           'trial.get("initial_pelvis_z_m"),\n'
                           '            "Initial recorded root differs from report")\n'
                           '    return rows, clock_error\n'
                           '\n'
                           '\n'
                           'def compile_import(root, report_relative, trial_label, stage_relative):\n'
                           '    """Read the evidence once and construct one ordinary canonical scene."""\n'
                           '    from box_stage import validate_stage\n'
                           '    report_raw, report_sha = read_evidence(root, report_relative)\n'
                           '    report = strict_json(report_raw)\n'
                           '    require(isinstance(report, dict) and report.get("schema") == REPORT_SCHEMA\n'
                           '            and report.get("status") == "MOVING_TARGET_EXPERIMENT_COMPLETE",\n'
                           '            "Expected a completed Step 38 experiment report")\n'
                           '    require_name(trial_label, "Trial")\n'
                           '    candidates = [t for t in report.get("trials", []) if t.get("label") == '
                           'trial_label]\n'
                           '    require(len(candidates) == 1, "Trial absent or duplicated")\n'
                           '    trial = candidates[0]\n'
                           '    # This gate establishes a complete supported recording, not a passing '
                           'motion.\n'
                           '    require(trial.get("completed") is True, "This importer requires a complete '
                           'trial; partial recordings are retained separately")\n'
                           '    canonical_relative = sibling_file(report_relative, '
                           'trial.get("canonical_file"))\n'
                           '    require(canonical_relative.endswith("_canonical.jsonl.gz"), "Expected a '
                           'canonical, not dense/target, recording")\n'
                           '    canonical_raw, canonical_sha = read_evidence(root, canonical_relative, '
                           'trial.get("canonical_sha256"))\n'
                           '    model_relative = sibling_file(report_relative, report.get("model_file"))\n'
                           '    _, model_sha = read_evidence(root, model_relative, '
                           'report.get("model_sha256"))\n'
                           '    expected_stage = report.get("input_sha256", {}).get(stage_relative)\n'
                           '    require(expected_stage is not None, "Stage source is not bound by the '
                           'experiment report")\n'
                           '    stage_raw, stage_sha = read_evidence(root, stage_relative, expected_stage)\n'
                           '    original = strict_json(stage_raw)\n'
                           '    stage = copy.deepcopy(validate_stage(original.get("stage")))\n'
                           '    # Binding the historical FK/surface definitions prevents importing with a\n'
                           '    # different body while retaining the same state numbers and claiming '
                           'parity.\n'
                           '    definitions = {}\n'
                           '    for name in ("kinematics.py", "body_geometry.py", "surface_geometry.py", '
                           '"shoe_geometry.py"):\n'
                           '        relative = f"src/{name}"\n'
                           '        expected = report.get("input_sha256", {}).get(relative)\n'
                           '        require(isinstance(expected, str), f"Report lacks canonical body '
                           'definition: {relative}")\n'
                           '        path = Path(root) / relative\n'
                           '        require(not (Path(root)/"src").is_symlink() and not path.is_symlink() '
                           'and path.is_file(),\n'
                           '                f"Missing ordinary body definition: {relative}")\n'
                           '        require(sha256(path.read_bytes()) == expected, f"Canonical body changed '
                           'since recording: {relative}")\n'
                           '        definitions[relative] = expected\n'
                           '    rows, clock_error = read_recording(canonical_raw, trial)\n'
                           '    frames = [{"frame": i + 1, "time_seconds": row["time_seconds"],\n'
                           '               "people": [copy.deepcopy(row["person"]) ]} for i, row in '
                           'enumerate(rows)]\n'
                           '    motion = {"model": MODEL, "trial": trial_label,\n'
                           '              "source_report": report_relative, "source_report_sha256": '
                           'report_sha,\n'
                           '              "canonical_file": canonical_relative, "canonical_sha256": '
                           'canonical_sha,\n'
                           '              "physics_model_file": model_relative, "physics_model_sha256": '
                           'model_sha,\n'
                           '              "stage_source": stage_relative, "stage_source_sha256": stage_sha,\n'
                           '              "source_sample_rate_hz": SAMPLE_RATE_HZ,\n'
                           '              "recorded_samples": len(rows),\n'
                           '              "clock_roundoff_tolerance_s": CLOCK_TOLERANCE_S,\n'
                           '              "canonical_definition_sha256": definitions}\n'
                           '    clip = {"schema": "dancemotion.scene.v1", "fps": SAMPLE_RATE_HZ,\n'
                           '            "stage": stage, "motion": motion, "frames": frames}\n'
                           '    validate_scene(clip)\n'
                           '    receipt = {"status": "RECORDED_MOTION_SOURCE_VERIFIED", "trial": '
                           'trial_label,\n'
                           '               "person_id": rows[0]["person"]["id"], "samples": len(rows),\n'
                           '               "sample_rate_hz": SAMPLE_RATE_HZ,\n'
                           '               "first_recorded_time_s": rows[0]["time_seconds"],\n'
                           '               "last_recorded_time_s": rows[-1]["time_seconds"],\n'
                           '               "sample_span_s": (len(rows)-1)/SAMPLE_RATE_HZ,\n'
                           '               "maximum_clock_roundoff_s": clock_error,\n'
                           '               "stored_timestamps_preserved": True, '
                           '"person_states_exactly_preserved": True,\n'
                           '               "source_trial_completed": trial["completed"],\n'
                           '               "source_motion_verdict": '
                           'copy.deepcopy(trial.get("motion_verdict")),\n'
                           '               "input_sha256": {report_relative: report_sha, canonical_relative: '
                           'canonical_sha,\n'
                           '                                model_relative: model_sha, stage_relative: '
                           'stage_sha, **definitions},\n'
                           '               "simulation_steps_performed": 0, "retargeting_or_floor_repair": '
                           'False,\n'
                           '               "limitations": ["Recording fidelity, not a new physics or '
                           'controller qualification",\n'
                           '                   "100 Hz saved canonical states, not every 1000/2000 Hz '
                           'integration state",\n'
                           '                   "Rigid collision soles and rendered deforming shoes are '
                           'different surface models",\n'
                           '                   "Original world positions and all rotations retained; no '
                           'stage-slot relocation",\n'
                           '                   "Frame 1..N spans (N-1)/100 seconds; an encoded N-frame video '
                           'would include an extra frame interval",\n'
                           '                   "No training labels, image sequence, forces or sub-sample '
                           'truth produced"]}\n'
                           '    return clip, receipt\n'
                           '\n'
                           '\n'
                           'def validate_recorded_clip(clip, root=None):\n'
                           '    """Reconstruct from hash-bound ACTUAL samples and require exact '
                           'fidelity."""\n'
                           '    root = ROOT if root is None else Path(root)\n'
                           '    motion = clip.get("motion")\n'
                           '    require(isinstance(motion, dict) and motion.get("model") == MODEL, "Missing '
                           'recorded-motion provenance")\n'
                           '    expected, receipt = compile_import(root, motion.get("source_report"), '
                           'motion.get("trial"),\n'
                           '                                       motion.get("stage_source"))\n'
                           '    require(clip == expected, "Scene differs from its recorded evidence; no root '
                           'offsets, pose edits, clock changes or camera refits")\n'
                           '    return receipt\n'
                           '\n'
                           '\n'
                           'def recheck_inputs(root, receipt):\n'
                           '    for relative, expected in receipt["input_sha256"].items():\n'
                           '        if relative.startswith("data/"):\n'
                           '            read_evidence(root, relative, expected)\n'
                           '        else:\n'
                           '            path = Path(root) / relative\n'
                           '            require(not path.is_symlink() and path.is_file() and '
                           'sha256(path.read_bytes()) == expected,\n'
                           '                    f"Input changed during operation: {relative}")\n'
                           '\n'
                           '\n'
                           'def main():\n'
                           '    from box_stage import measure_geometry, output_path, publish_json\n'
                           '    p = argparse.ArgumentParser(description=__doc__)\n'
                           '    p.add_argument("--report", default="data/mujoco_step38/report.json")\n'
                           '    p.add_argument("--trial", default="arm_motion_1000hz")\n'
                           '    p.add_argument("--stage-source", default="data/phrase_step33.json")\n'
                           '    p.add_argument("--output-name", default="physics_step39")\n'
                           '    args = p.parse_args()\n'
                           '    name = require_name(args.output_name, "Output name")\n'
                           '    source_path = output_path(Path("data") / f"{name}.json")\n'
                           '    report_path = output_path(Path("data") / f"{name}_import_report.json")\n'
                           '    require(not source_path.exists() and not report_path.exists(), "Output '
                           'exists; choose a fresh output name")\n'
                           '    clip, receipt = compile_import(ROOT, args.report, args.trial, '
                           'args.stage_source)\n'
                           '    receipt["geometry_measurements"] = measure_geometry(clip)\n'
                           '    recheck_inputs(ROOT, receipt)\n'
                           '    publish_json(source_path, clip)\n'
                           '    # Re-read the actual serialized scene, not an unpersisted Python object.\n'
                           '    written = strict_json(source_path.read_bytes())\n'
                           '    validate_recorded_clip(written, ROOT)\n'
                           '    receipt["scene_file"] = str(source_path.relative_to(ROOT))\n'
                           '    receipt["scene_sha256"] = sha256(source_path.read_bytes())\n'
                           '    recheck_inputs(ROOT, receipt)\n'
                           '    receipt["inputs_unchanged"] = True\n'
                           '    publish_json(report_path, receipt)\n'
                           '    print("RECORDED_MOTION_SOURCE_VERIFIED", flush=True)\n'
                           '    print(f"Trial: {args.trial} | Samples: {len(clip[\'frames\'])} | Timeline: '
                           '100 Hz | Sample span: {receipt[\'sample_span_s\']:g} s")\n'
                           '    print("Minimum rendered-surface clearance (preserved, m):", '
                           'receipt["geometry_measurements"]["minimum_active_surface_clearance_m"])\n'
                           '    print("Recording-to-frame clock roundoff (s):", '
                           'receipt["maximum_clock_roundoff_s"])\n'
                           '    print("Source:", source_path)\n'
                           '    print("Report:", report_path)\n'
                           '    print("No simulation, smoothing, target substitution, root adjustment or '
                           'floor correction.")\n'
                           '\n'
                           '\n'
                           'if __name__ == "__main__":\n'
                           '    main()\n',
 'tests/test_recorded_motion.py': '"""Recording boundary tests. Fixtures here are constructed data, NOT '
                                  'native physics."""\n'
                                  'import ast\n'
                                  'import copy\n'
                                  'import gzip\n'
                                  'import hashlib\n'
                                  'import json\n'
                                  'import math\n'
                                  'from pathlib import Path\n'
                                  'import sys\n'
                                  'import tempfile\n'
                                  'import unittest\n'
                                  'from unittest.mock import patch\n'
                                  '\n'
                                  'ROOT = Path(__file__).resolve().parents[1]\n'
                                  "sys.path.insert(0, str(ROOT/'src'))\n"
                                  'import recorded_motion as rm\n'
                                  'import box_stage as stage\n'
                                  'import inspection_scene as inspector\n'
                                  'from kinematics import make_dancer\n'
                                  'from surface_geometry import body_capsules\n'
                                  '\n'
                                  '\n'
                                  'def encoded(value):\n'
                                  "    return (json.dumps(value, allow_nan=False) + '\\n').encode()\n"
                                  '\n'
                                  '\n'
                                  'def make_fixture(root):\n'
                                  "    (root/'data/run').mkdir(parents=True)\n"
                                  "    (root/'src').mkdir()\n"
                                  '    inputs = {}\n'
                                  '    for name in '
                                  "('kinematics.py','body_geometry.py','surface_geometry.py','shoe_geometry.py'):\n"
                                  "        raw = (ROOT/'src'/name).read_bytes()\n"
                                  "        (root/'src'/name).write_bytes(raw)\n"
                                  "        inputs['src/'+name] = rm.sha256(raw)\n"
                                  "    source = {'stage':stage.stage_spec('single_small')}\n"
                                  '    original = encoded(source)\n'
                                  "    (root/'data/stage.json').write_bytes(original)\n"
                                  "    inputs['data/stage.json'] = rm.sha256(original)\n"
                                  '    model = b\'<mujoco model="ARTIFICIAL_FIXTURE_NOT_PHYSICS"/>\\n\'\n'
                                  "    (root/'data/run/model.xml').write_bytes(model)\n"
                                  '    rows = []\n'
                                  '    for index, z in enumerate((.971, .9696, .9698)):\n'
                                  '        p = '
                                  "{'id':'physics_dancer_001','root_position':[0.,index*.00002,z],\n"
                                  "             'local_rotations':{name:[1.,0.,0.,0.] for name in "
                                  'make_dancer().joints}}\n'
                                  '        angle = index*.001\n'
                                  '        '
                                  "p['local_rotations']['left_shoulder']=[math.cos(angle/2),0.,math.sin(angle/2),0.]\n"
                                  "        rows.append({'time_seconds':index/100,'person':p})\n"
                                  "    compressed = gzip.compress(b''.join(encoded(row) for row in "
                                  'rows),mtime=0)\n'
                                  "    (root/'data/run/move_canonical.jsonl.gz').write_bytes(compressed)\n"
                                  '    trial = '
                                  "{'label':'move','completed':True,'canonical_file':'move_canonical.jsonl.gz',\n"
                                  '             '
                                  "'canonical_sha256':rm.sha256(compressed),'canonical_samples':len(rows),\n"
                                  "             'initial_pelvis_z_m':.971,'duration_s':.02,\n"
                                  "             'final_canonical_state':copy.deepcopy(rows[-1]['person']),\n"
                                  '             '
                                  "'motion_verdict':{'status':'CONSTRUCTED_TEST_ONLY','passed':False}}\n"
                                  '    report = '
                                  "{'schema':rm.REPORT_SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE',\n"
                                  "              'model_file':'model.xml','model_sha256':rm.sha256(model),\n"
                                  "              'input_sha256':inputs,'trials':[trial]}\n"
                                  "    (root/'data/run/report.json').write_bytes(encoded(report))\n"
                                  '    return report, rows\n'
                                  '\n'
                                  '\n'
                                  'class BoundaryTests(unittest.TestCase):\n'
                                  '    def setUp(self):\n'
                                  '        self.tmp = tempfile.TemporaryDirectory()\n'
                                  '        self.root = Path(self.tmp.name)\n'
                                  '        self.report, self.rows = make_fixture(self.root)\n'
                                  '\n'
                                  '    def tearDown(self):\n'
                                  '        self.tmp.cleanup()\n'
                                  '\n'
                                  '    def compile(self):\n'
                                  '        return '
                                  "rm.compile_import(self.root,'data/run/report.json','move','data/stage.json')\n"
                                  '\n'
                                  '    def rewrite(self, rows=None):\n'
                                  '        if rows is not None:\n'
                                  "            raw=gzip.compress(b''.join(encoded(row) for row in "
                                  'rows),mtime=0)\n'
                                  '            '
                                  "(self.root/'data/run/move_canonical.jsonl.gz').write_bytes(raw)\n"
                                  "            self.report['trials'][0]['canonical_sha256']=rm.sha256(raw)\n"
                                  '        '
                                  "(self.root/'data/run/report.json').write_bytes(encoded(self.report))\n"
                                  '\n'
                                  '    def test_actual_states_timestamps_identity_and_count_exact(self):\n'
                                  '        clip,receipt=self.compile()\n'
                                  "        self.assertEqual(clip['fps'],100)\n"
                                  "        self.assertEqual([f['frame'] for f in clip['frames']],[1,2,3])\n"
                                  "        for frame,row in zip(clip['frames'],self.rows):\n"
                                  "            self.assertEqual(frame['people'],[row['person']])\n"
                                  "            self.assertEqual(frame['time_seconds'],row['time_seconds'])\n"
                                  "        self.assertEqual(receipt['simulation_steps_performed'],0)\n"
                                  "        self.assertFalse(receipt['retargeting_or_floor_repair'])\n"
                                  '\n'
                                  '    def test_fixed_room_camera_light_spec_exact(self):\n'
                                  '        clip,_=self.compile()\n'
                                  "        self.assertEqual(clip['stage'],stage.stage_spec('single_small'))\n"
                                  '        '
                                  "self.assertEqual(clip['frames'][0]['people'][0]['root_position'][:2],[0.,0.])\n"
                                  '        '
                                  "self.assertEqual(clip['stage']['capture_rig'],stage.stage_spec()['capture_rig'])\n"
                                  '\n'
                                  '    def test_input_files_and_objects_unchanged(self):\n'
                                  '        before={p.relative_to(self.root):p.read_bytes() for p in '
                                  "self.root.rglob('*') if p.is_file()}\n"
                                  '        clip,_=self.compile(); snapshot=copy.deepcopy(clip)\n'
                                  '        rm.validate_recorded_clip(clip,self.root)\n'
                                  '        self.assertEqual(clip,snapshot)\n'
                                  '        self.assertEqual(before,{p.relative_to(self.root):p.read_bytes() '
                                  "for p in self.root.rglob('*') if p.is_file()})\n"
                                  '\n'
                                  '    def test_small_floor_penetration_retained_not_corrected(self):\n'
                                  '        clip,_=self.compile()\n'
                                  "        with patch.object(stage,'ROOT',self.root): "
                                  'result=stage.analyze_clip(clip)\n'
                                  "        self.assertLess(result['minimum_active_surface_clearance_m'],0.)\n"
                                  '        '
                                  "self.assertEqual(clip['frames'][1]['people'][0]['root_position'][2],.9696)\n"
                                  "        self.assertGreater(result['maximum_material_anchor_drift_m'],0.)\n"
                                  "        self.assertTrue(result['recorded_sample_match'])\n"
                                  '\n'
                                  '    def test_render_evaluation_preserves_recorded_state(self):\n'
                                  "        clip,_=self.compile(); person=clip['frames'][1]['people'][0]\n"
                                  '        before=copy.deepcopy(person);rig=make_dancer()\n'
                                  '        '
                                  'positions,surface=inspector.evaluate_pose(rig,body_capsules(rig),person)\n'
                                  '        self.assertEqual(person,before)\n'
                                  "        self.assertLess(surface['minimum_clearance'],0.)\n"
                                  '        '
                                  "self.assertEqual(positions['pelvis'],tuple(person['root_position']))\n"
                                  '        with self.assertRaises(ValueError): '
                                  'inspector.pose_state(rig,body_capsules(rig),person)\n'
                                  '\n'
                                  '    def test_legacy_plan_still_rejects_penetrating_authoring(self):\n'
                                  "        clip,_=self.compile();clip.pop('stage');clip.pop('motion')\n"
                                  '        with self.assertRaises(ValueError): inspector.plan_scene(clip)\n'
                                  '\n'
                                  '    def test_recording_can_preserve_completed_behavioral_failure(self):\n'
                                  '        clip,receipt=self.compile()\n'
                                  "        self.assertFalse(receipt['source_motion_verdict']['passed'])\n"
                                  '        '
                                  "self.assertEqual(receipt['status'],'RECORDED_MOTION_SOURCE_VERIFIED')\n"
                                  "        self.assertNotIn('physics_passed',receipt)\n"
                                  '\n'
                                  '    def test_modified_root_rotation_timestamp_or_id_rejected(self):\n'
                                  '        for kind in '
                                  "('root','rotation','time','id','frame','fps','count'):\n"
                                  '            clip,_=self.compile()\n'
                                  '            if '
                                  "kind=='root':clip['frames'][1]['people'][0]['root_position'][2]+=.0001\n"
                                  '            if '
                                  "kind=='rotation':clip['frames'][1]['people'][0]['local_rotations']['pelvis']=[1.,0.,0.,.001]\n"
                                  "            if kind=='time':clip['frames'][1]['time_seconds']+=.001\n"
                                  "            if kind=='id':clip['frames'][1]['people'][0]['id']='other'\n"
                                  "            if kind=='frame':clip['frames'][1]['frame']=4\n"
                                  "            if kind=='fps':clip['fps']=24\n"
                                  "            if kind=='count':clip['frames'].pop()\n"
                                  '            with '
                                  'self.subTest(kind=kind),self.assertRaises(ValueError):rm.validate_recorded_clip(clip,self.root)\n'
                                  '\n'
                                  '    def test_extra_unknown_source_fields_rejected(self):\n'
                                  "        for field in ('unknown','allow_penetration','target'):\n"
                                  '            clip,_=self.compile();clip[field]=True\n'
                                  '            with '
                                  'self.subTest(field=field),self.assertRaises(ValueError):rm.validate_recorded_clip(clip,self.root)\n'
                                  '\n'
                                  '    def test_changed_room_lighting_or_camera_rejected(self):\n'
                                  "        for key in ('room','lighting','camera'):\n"
                                  '            clip,_=self.compile()\n'
                                  "            if key=='room':clip['stage']['room']['floor_top_z_m']-=.01\n"
                                  '            if '
                                  "key=='lighting':clip['stage']['lighting']['area_power_w']+=1\n"
                                  "            if key=='camera':clip['stage']['capture_rig']['lens_mm']+=1\n"
                                  '            with '
                                  'self.subTest(key=key),self.assertRaises(ValueError):rm.validate_recorded_clip(clip,self.root)\n'
                                  '\n'
                                  '    def test_modified_dependency_rejected(self):\n'
                                  "        (self.root/'src/kinematics.py').write_text('changed')\n"
                                  "        with self.assertRaisesRegex(ValueError,'body "
                                  "changed'):self.compile()\n"
                                  '\n'
                                  '    def test_changed_recording_and_model_hash_rejected(self):\n'
                                  "        for filename in ('move_canonical.jsonl.gz','model.xml'):\n"
                                  "            path=self.root/'data/run'/filename; old=path.read_bytes()\n"
                                  "            path.write_bytes(old+b'changed')\n"
                                  '            with '
                                  "self.subTest(filename=filename),self.assertRaisesRegex(ValueError,'hash "
                                  "mismatch'):self.compile()\n"
                                  '            path.write_bytes(old)\n'
                                  '\n'
                                  '    def test_report_edit_after_import_rejected(self):\n'
                                  "        clip,_=self.compile();self.report['note']='later "
                                  "change';self.rewrite()\n"
                                  '        with '
                                  'self.assertRaises(ValueError):rm.validate_recorded_clip(clip,self.root)\n'
                                  '\n'
                                  '    def test_source_stage_changed_rejected(self):\n'
                                  '        '
                                  "(self.root/'data/stage.json').write_bytes(encoded({'stage':stage.stage_spec()}))\n"
                                  "        with self.assertRaisesRegex(ValueError,'hash "
                                  "mismatch'):self.compile()\n"
                                  '\n'
                                  '    def test_missing_file_and_symlink_refused(self):\n'
                                  '        '
                                  "path=self.root/'data/run/model.xml';old=path.read_bytes();path.unlink()\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  '        '
                                  "target=self.root/'other.xml';target.write_bytes(old);path.symlink_to(target)\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_escaping_or_absolute_recording_path_refused(self):\n'
                                  '        for bad in '
                                  "('../model.xml','/tmp/model.xml','a/b','a\\\\b','..'):\n"
                                  "            self.report['model_file']=bad;self.rewrite()\n"
                                  '            with '
                                  'self.subTest(bad=bad),self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_duplicate_trial_and_wrong_report_type_refused(self):\n'
                                  '        '
                                  "self.report['trials'].append(copy.deepcopy(self.report['trials'][0]));self.rewrite()\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  '        '
                                  "self.report['trials'].pop();self.report['schema']='target_only';self.rewrite()\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_incomplete_experiment_and_trial_refused(self):\n'
                                  "        self.report['status']='running';self.rewrite()\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  "        self.report['status']='MOVING_TARGET_EXPERIMENT_COMPLETE'\n"
                                  "        self.report['trials'][0]['completed']=False;self.rewrite()\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_sample_count_missing_duplicate_out_of_order_refused(self):\n'
                                  '        for indices in ([0,2],[0,1,1],[0,2,1],[0,1,2,2]):\n'
                                  '            self.rewrite([self.rows[i] for i in indices])\n'
                                  '            with '
                                  'self.subTest(indices=indices),self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_resampling_required_is_not_silent(self):\n'
                                  '        '
                                  "rows=copy.deepcopy(self.rows);rows[1]['time_seconds']=.011;self.rewrite(rows)\n"
                                  "        with self.assertRaisesRegex(ValueError,'no automatic "
                                  "resampling'):self.compile()\n"
                                  '\n'
                                  '    def test_clock_roundoff_is_measured_and_original_preserved(self):\n'
                                  '        '
                                  "rows=copy.deepcopy(self.rows);rows[1]['time_seconds']+=1e-12;self.rewrite(rows)\n"
                                  '        clip,receipt=self.compile()\n'
                                  '        '
                                  "self.assertEqual(clip['frames'][1]['time_seconds'],rows[1]['time_seconds'])\n"
                                  "        self.assertGreater(receipt['maximum_clock_roundoff_s'],0.)\n"
                                  "        self.assertEqual(receipt['sample_span_s'],.02)\n"
                                  '\n'
                                  '    def test_final_state_or_duration_mismatch_refused(self):\n'
                                  "        self.report['trials'][0]['duration_s']=.03;self.rewrite()\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  "        self.report['trials'][0]['duration_s']=.02\n"
                                  '        '
                                  "self.report['trials'][0]['final_canonical_state']['root_position'][0]=1.;self.rewrite()\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_identity_discontinuity_refused(self):\n'
                                  '        '
                                  "rows=copy.deepcopy(self.rows);rows[1]['person']['id']='other';self.rewrite(rows)\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_missing_rotation_and_nonunit_quaternion_refused(self):\n'
                                  "        for case in ('missing','nonunit','zero'):\n"
                                  '            rows=copy.deepcopy(self.rows)\n'
                                  '            if '
                                  "case=='missing':rows[1]['person']['local_rotations'].pop('head')\n"
                                  '            if '
                                  "case=='nonunit':rows[1]['person']['local_rotations']['head']=[2.,0.,0.,0.]\n"
                                  '            if '
                                  "case=='zero':rows[1]['person']['local_rotations']['head']=[0.,0.,0.,0.]\n"
                                  '            self.rewrite(rows)\n'
                                  '            with '
                                  'self.subTest(case=case),self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_quaternion_sign_kept_exact(self):\n'
                                  '        '
                                  "rows=copy.deepcopy(self.rows);rows[1]['person']['local_rotations']['head']=[-1.,0.,0.,0.]\n"
                                  '        self.rewrite(rows);clip,_=self.compile()\n'
                                  '        '
                                  "self.assertEqual(clip['frames'][1]['people'][0],rows[1]['person'])\n"
                                  '\n'
                                  '    def test_target_state_cannot_replace_actual_envelope(self):\n'
                                  '        '
                                  "rows=copy.deepcopy(self.rows);rows[1]['target_person']=rows[1].pop('person');self.rewrite(rows)\n"
                                  '        with self.assertRaises(ValueError):self.compile()\n'
                                  '\n'
                                  '    def test_input_receipt_detects_mutation(self):\n'
                                  '        _,receipt=self.compile()\n'
                                  "        (self.root/'data/run/model.xml').write_bytes(b'changed')\n"
                                  '        with '
                                  'self.assertRaises(ValueError):rm.recheck_inputs(self.root,receipt)\n'
                                  '\n'
                                  '    def test_deterministic_no_shared_output_state(self):\n'
                                  '        '
                                  'a,ra=self.compile();b,rb=self.compile();self.assertEqual(a,b);self.assertEqual(ra,rb)\n'
                                  "        a['frames'][0]['people'][0]['root_position'][0]=10\n"
                                  '        '
                                  "self.assertEqual(b['frames'][0]['people'][0]['root_position'][0],0.)\n"
                                  '\n'
                                  '    def test_room_population_and_framing_still_required(self):\n'
                                  '        clip,_=self.compile()\n'
                                  '        for frame in '
                                  "clip['frames']:frame['people'][0]['root_position'][0]=7.9\n"
                                  '        with self.assertRaises(ValueError):stage.measure_geometry(clip)\n'
                                  '\n'
                                  '\n'
                                  'class ArchitectureTests(unittest.TestCase):\n'
                                  '    def test_duplicate_nonfinite_json_refused(self):\n'
                                  '        for text in (\'{"x":1,"x":2}\', \'{"x":NaN}\', '
                                  '\'{"x":Infinity}\'):\n'
                                  '            with '
                                  'self.subTest(text=text),self.assertRaises(ValueError):rm.strict_json(text)\n'
                                  '\n'
                                  '    def test_no_simulator_or_new_renderer_in_import(self):\n'
                                  "        text=(ROOT/'src/recorded_motion.py').read_text()\n"
                                  "        for forbidden in ('import mujoco','import bpy','mj_step(', "
                                  "'mj_forward(', 'set_actor(', 'shape_key_add('):\n"
                                  '            self.assertNotIn(forbidden,text)\n'
                                  '\n'
                                  '    def '
                                  'test_shared_bake_and_readback_use_measurements_not_pose_repair(self):\n'
                                  "        tree=ast.parse((ROOT/'src/inspection_scene.py').read_text())\n"
                                  "        for name in ('bake_samples','verify_loaded'):\n"
                                  '            function=next(n for n in tree.body if '
                                  'isinstance(n,ast.FunctionDef) and n.name==name)\n'
                                  '            calls=[n.func.id for n in ast.walk(function) if '
                                  'isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]\n'
                                  "            self.assertIn('evaluate_pose',calls)\n"
                                  "            self.assertNotIn('pose_state',calls)\n"
                                  "            if name=='verify_loaded':self.assertNotIn('set_actor',calls)\n"
                                  "        self.assertIn('GEOMETRY_TOLERANCE_M = "
                                  "1e-6',(ROOT/'src/inspection_scene.py').read_text())\n"
                                  '\n'
                                  '    def test_authored_floor_and_anchor_contracts_retained(self):\n'
                                  '        clip=stage.build_clip(1)\n'
                                  '        report=stage.analyze_clip(clip)\n'
                                  "        self.assertEqual(report['status'],'BOX_STAGE_SOURCE_VERIFIED')\n"
                                  "        self.assertTrue(report['prescribed_sample_match'])\n"
                                  "        clip['frames'][1]['people'][0]['root_position'][2]-=.001\n"
                                  '        with self.assertRaises(ValueError):stage.analyze_clip(clip)\n'
                                  '\n'
                                  '    def test_existing_output_refused(self):\n'
                                  '        with tempfile.TemporaryDirectory() as temp:\n'
                                  '            '
                                  "root=Path(temp);path=root/'old.json';path.write_bytes(b'original')\n"
                                  '            with '
                                  "self.assertRaises(FileExistsError):stage.publish_json(path,{'new':True})\n"
                                  "            self.assertEqual(path.read_bytes(),b'original')\n"
                                  '\n'
                                  '\n'
                                  "if __name__=='__main__':\n"
                                  '    unittest.main(verbosity=2)\n'}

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


def _stop_preflight_process(process):
    """Reap an interrupted test; on POSIX also stop its isolated process group."""
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        elif process.poll() is None:
            process.kill()
    except ProcessLookupError:
        pass
    process.wait()


def run_preflight_test(stage, name, timeout_seconds, heartbeat_seconds=15.0):
    """Run the original script in full; elapsed time is not a correctness result.

    -u flushes child Python output. -v names unittest cases without changing the
    test definitions; the retained plain-script test does not consume arguments.
    The finite wall-clock budget is an execution policy, not a geometry tolerance.
    A heartbeat only says the process has not exited, not that it is progressing.
    """
    if timeout_seconds <= 0 or heartbeat_seconds <= 0:
        raise ValueError("Preflight time limits must be positive")
    command = [sys.executable, "-B", "-u", str(stage / "tests" / name), "-v"]
    print(f"Preflight: {name} (wall-clock limit {timeout_seconds:g}s)", flush=True)
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=stage,
                               start_new_session=(os.name == "posix"))
    try:
        while True:
            remaining = timeout_seconds - (time.monotonic() - started)
            code = process.poll()
            if code is not None:
                break
            if remaining <= 0:
                raise RuntimeError(
                    f"Preflight execution budget exhausted: {name} after "
                    f"{timeout_seconds:g} seconds. No project files installed. "
                    "The named test above did not finish; do not skip it.")
            try:
                code = process.wait(timeout=min(heartbeat_seconds, remaining))
                break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - started
                print(f"\nPREFLIGHT_RUNNING {name}: elapsed={elapsed:.0f}s; "
                      f"limit={timeout_seconds:g}s; no verdict yet", flush=True)
        if code != 0:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        _stop_preflight_process(process)
        raise
    elapsed = time.monotonic() - started
    print(f"PREFLIGHT_SCRIPT_PASS {name}: {elapsed:.2f}s", flush=True)
    return {"script": name, "exit_code": code, "elapsed_seconds": elapsed,
            "wall_clock_limit_seconds": timeout_seconds}


def preflight(root, test_timeout_seconds=1800):
    results = []
    with tempfile.TemporaryDirectory(prefix="dancemotion-recording-preflight-") as td:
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
            results.append(run_preflight_test(stage, name, test_timeout_seconds))
    print(f"STEP39_RECORDED_MOTION_PREFLIGHT_PASS ({len(TESTS)} test scripts; no Blender execution)",flush=True)
    return results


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
    parser.add_argument("--test-timeout-seconds", type=int, default=1800,
                        help="Wall-clock budget per complete test script (default: 1800). All checks still run.")
    args=parser.parse_args()
    if args.test_timeout_seconds <= 0:
        parser.error("--test-timeout-seconds must be positive")
    if sys.flags.optimize:
        parser.error("Do not use Python -O: preflight includes assertion-based tests")
    root=Path.cwd().resolve()
    print("Project:",root,flush=True)
    already=inspect(root)
    for name in PAYLOAD:
        print(("Replace: " if name in MODIFIED else "Add: ")+name,flush=True)
    preflight_results = preflight(root, args.test_timeout_seconds)
    if args.check:
        print("STEP39_RECORDED_MOTION_CHECKED: project files unchanged")
        return
    if already:
        print("STEP39_RECORDED_MOTION_ALREADY_INSTALLED")
        return
    if inspect(root):
        raise RuntimeError("Installation state changed during preflight")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup=path_in(root,f"data/source_backups/step39-recorded-motion-{stamp}")
    backup.mkdir(parents=True,exist_ok=False)
    old={name:path_in(root,name).read_bytes() for name in MODIFIED}
    for name,data in old.items():
        target=backup/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
    receipt={"status":"prepared", "modified":sorted(MODIFIED),
             "installer_revision":"step39-recorded-motion-v1", "preflight_results":preflight_results,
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
    print("STEP39_RECORDED_MOTION_INSTALLED")
    print("Next: import the recorded Step 38 states and export with the existing inspection path; read docs/step39_recorded_motion.md.")


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as error:
        print("STEP39_RECORDED_MOTION_STOP:",error,file=sys.stderr)
        sys.exit(1)
