#!/usr/bin/env python3
"""DanceMotion Step 26: rendered-surface floor contact.

Run from ~/Projects/DanceMotion:
    python3 /path/to/dancemotion_step26.py --check
    python3 /path/to/dancemotion_step26.py --apply

No network access, package installation, sudo, or Blender execution.
The check builds proposed sources in a temporary directory and runs the
math tests there. Apply repeats that preflight, backs up changed files,
and installs only the explicitly listed project source/test files.
Generated scenes/images/labels are not modified by this script.

The capsule-only geometry/contact helpers remain historical diagnostic
fixtures. The current scene generator/renderer use one active surface:
25 non-foot capsules and two deformed shoe meshes. Old foot capsules
and fixed heel/forefoot markers are not active physical contacts.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PAYLOADS = {'src/shoe_geometry.py': '"""One closed shoe per foot, bound to existing FK joints.\n'
                         'Upper and lower section depths are rest-shape parameters, in meters.\n'
                         'These parameters do not depend on floor height or the posed world state.\n'
                         '"""\n'
                         'import math\n'
                         'from kinematics import add, rotate\n'
                         '# joint, forward offset, half-width, upper depth, lower depth\n'
                         'STATIONS = (\n'
                         "    ('hindfoot', -.028, .028, .025, .055),\n"
                         "    ('hindfoot',  .000, .039, .036, .065),\n"
                         "    ('midfoot',   .000, .042, .036, .040),\n"
                         "    ('forefoot',  .000, .049, .040, .040),\n"
                         "    ('mtp',       .000, .047, .040, .040),\n"
                         "    ('toe',       .000, .035, .032, .040),\n"
                         "    ('toe',       .028, .014, .014, .020),\n"
                         ')\n'
                         '\n'
                         'def shoe_mesh(positions, orientations, side, radial=12):\n'
                         "    if side not in ('left','right'): raise ValueError('Invalid foot')\n"
                         '    if not isinstance(radial,int) or isinstance(radial,bool) or radial<4 or '
                         'radial%4:\n'
                         "        raise ValueError('radial must be a positive multiple of four (>=4)')\n"
                         '    vertices=[]; faces=[]; centers=[]\n'
                         '    for joint,forward,width,upper,lower in STATIONS:\n'
                         "        name=f'{side}_{joint}'; origin=positions[name]; "
                         'orientation=orientations[name]\n'
                         '        centers.append(add(origin,rotate(orientation,(0,forward,0))))\n'
                         '        for k in range(radial):\n'
                         '            angle=2*math.pi*k/radial; s=math.sin(angle)\n'
                         '            z=(upper if s>=0 else lower)*s\n'
                         '            '
                         'vertices.append(add(origin,rotate(orientation,(width*math.cos(angle),forward,z))))\n'
                         '    for ring in range(len(STATIONS)-1):\n'
                         '        for k in range(radial):\n'
                         '            a=ring*radial+k; b=ring*radial+(k+1)%radial\n'
                         '            c=(ring+1)*radial+k; d=(ring+1)*radial+(k+1)%radial\n'
                         '            faces.extend(((a,c,b),(b,c,d)))\n'
                         '    rear=len(vertices); vertices.append(centers[0]); front=len(vertices); '
                         'vertices.append(centers[-1])\n'
                         '    last=(len(STATIONS)-1)*radial\n'
                         '    for k in range(radial):\n'
                         '        next_k=(k+1)%radial\n'
                         '        faces.extend(((rear,k,next_k),(front,last+next_k,last+k)))\n'
                         '    return vertices,faces\n'
                         '\n'
                         'def shoe_region_indices(radial=12):\n'
                         '    """Vertex regions, not prescribed ground contacts or force estimates."""\n'
                         '    return {\n'
                         "        'heel':tuple(i*radial+k for i in (0,1) for k in range(radial)),\n"
                         "        'forefoot':tuple(i*radial+k for i in (3,4) for k in range(radial)),\n"
                         "        'toe':tuple(i*radial+k for i in (5,6) for k in range(radial)),\n"
                         '    }\n',
 'src/surface_geometry.py': '"""Active body surface: non-foot capsules plus two exact shoe meshes.\n'
                            'Signed distances concern the horizontal floor only. No dynamics, self-\n'
                            'collision, force estimate or mesh self-intersection certification.\n'
                            '"""\n'
                            'import math\n'
                            'from body_geometry import make_body_geometry, floor_clearances\n'
                            'from shoe_geometry import shoe_mesh, shoe_region_indices\n'
                            '\n'
                            'FOOT_JOINTS = '
                            "frozenset(('ankle','hindfoot','midfoot','forefoot','mtp','toe'))\n"
                            '\n'
                            'def replaced_by_shoe(volume):\n'
                            "    return all(name.rsplit('_',1)[-1] in FOOT_JOINTS for name in "
                            '(volume.start,volume.end))\n'
                            '\n'
                            'def body_capsules(rig):\n'
                            '    return tuple(c for c in make_body_geometry(rig) if not '
                            'replaced_by_shoe(c))\n'
                            '\n'
                            'def evaluate_surface(positions, orientations, capsules, floor_z=0.0):\n'
                            '    """Evaluate the same shoe vertices rendered by Blender.\n'
                            '\n'
                            "    A triangle's signed distance to a plane is affine, so its minimum\n"
                            '    lies at a vertex. This is exact for this piecewise-linear mesh,\n'
                            '    not a smooth shoe or a future subdivision modifier.\n'
                            '    """\n'
                            "    if not math.isfinite(floor_z): raise ValueError('Non-finite floor "
                            "height')\n"
                            '    if any(replaced_by_shoe(c) for c in capsules):\n'
                            "        raise ValueError('Obsolete foot capsules cannot coexist with "
                            "active shoe meshes')\n"
                            '    clearances=floor_clearances(positions,capsules,floor_z)\n'
                            '    shoes={}; samples={}\n'
                            '    regions=shoe_region_indices()\n'
                            "    for side in ('left','right'):\n"
                            '        vertices, faces=shoe_mesh(positions,orientations,side)\n'
                            '        if not all(math.isfinite(x) for v in vertices for x in v):\n'
                            "            raise ValueError('Non-finite shoe vertex')\n"
                            "        shoes[side]={'vertices':vertices,'faces':faces}\n"
                            "        clearances[f'{side}_shoe']=min(v[2] for v in vertices)-floor_z\n"
                            '        for region,indices in regions.items():\n'
                            '            index=min(indices,key=lambda i: vertices[i][2])\n'
                            '            point=vertices[index]\n'
                            "            samples[f'{side}_{region}']={\n"
                            "                'vertex_index':index, 'position':point,\n"
                            "                'clearance':point[2]-floor_z,\n"
                            '            }\n'
                            '    if not clearances or not all(math.isfinite(v) for v in '
                            'clearances.values()):\n'
                            "        raise ValueError('Invalid surface clearances')\n"
                            '    return '
                            "{'clearances':clearances,'minimum_clearance':min(clearances.values()),\n"
                            "            'shoes':shoes,'shoe_region_samples':samples}\n",
 'src/foot_states.py': '"""Foot poses placed by their rendered surfaces; prescribed kinematics '
                       'only."""\n'
                       'import math\n'
                       'from surface_geometry import body_capsules, evaluate_surface\n'
                       '\n'
                       'def qx(degrees):\n'
                       '    half=math.radians(degrees)/2\n'
                       '    return (math.cos(half),math.sin(half),0.,0.)\n'
                       '\n'
                       'def generate_foot_state(rig,ankle_degrees,mtp_degrees,ground_gap=0.0):\n'
                       '    if not all(math.isfinite(v) for v in '
                       '(ankle_degrees,mtp_degrees,ground_gap)):\n'
                       "        raise ValueError('Angles and clearance must be finite')\n"
                       "    if ground_gap<0: raise ValueError('ground_gap must be nonnegative')\n"
                       '    rotations={}\n'
                       "    for side in ('left','right'):\n"
                       "        rotations[f'{side}_ankle']=qx(ankle_degrees)\n"
                       "        rotations[f'{side}_mtp']=qx(mtp_degrees)\n"
                       '    capsules=body_capsules(rig)\n'
                       '    '
                       'positions,orientations=rig.forward(rotations=rotations,root_position=(0,0,1))\n'
                       '    surface=evaluate_surface(positions,orientations,capsules)\n'
                       "    root=(0.,0.,1-surface['minimum_clearance']+ground_gap)\n"
                       '    positions,orientations=rig.forward(rotations=rotations,root_position=root)\n'
                       '    surface=evaluate_surface(positions,orientations,capsules)\n'
                       "    if abs(surface['minimum_clearance']-ground_gap)>1e-8:\n"
                       "        raise RuntimeError('Surface alignment invariant failed')\n"
                       "    return {'root_position':root,'local_rotations':rotations,\n"
                       '            '
                       "'positions':positions,'orientations':orientations,'surface':surface}\n",
 'tests/test_foot_states.py': '"""Foot-state acceptance uses the actual shoe surface, not foot '
                              'capsules."""\n'
                              'import math\n'
                              'import sys\n'
                              'from pathlib import Path\n'
                              "sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))\n"
                              'from kinematics import make_dancer\n'
                              'from foot_states import generate_foot_state\n'
                              'from surface_geometry import body_capsules, evaluate_surface\n'
                              'from shoe_geometry import shoe_mesh\n'
                              'rig=make_dancer()\n'
                              'assert len(rig.joints)==32\n'
                              'assert len(body_capsules(rig))==25\n'
                              "cases=[('Flat',0,0,0.),('Demi-pointe',-35,35,0.),('Pointed',-60,-10,.15)]\n"
                              'states={}\n'
                              "print('Configuration | Root Z | Heel surface | Forefoot surface | Shoe "
                              "minimum')\n"
                              'for name,a,m,gap in cases:\n'
                              '    state=generate_foot_state(rig,a,m,gap); states[name]=state; '
                              "surface=state['surface']\n"
                              "    assert len(surface['clearances'])==27\n"
                              "    assert abs(surface['minimum_clearance']-gap)<1e-9\n"
                              "    for side in ('left','right'):\n"
                              '        '
                              "vertices,faces=shoe_mesh(state['positions'],state['orientations'],side)\n"
                              "        assert vertices==surface['shoes'][side]['vertices']\n"
                              "        assert faces==surface['shoes'][side]['faces']\n"
                              '        assert abs(min(v[2] for v in vertices)-gap)<1e-9\n'
                              "        assert abs(surface['clearances'][f'{side}_shoe']-gap)<1e-9\n"
                              "        if name=='Flat':\n"
                              "            for region in ('heel','forefoot'):\n"
                              '                assert '
                              "abs(surface['shoe_region_samples'][f'{side}_{region}']['clearance'])<1e-9\n"
                              "        elif name=='Demi-pointe':\n"
                              '            assert '
                              "abs(surface['shoe_region_samples'][f'{side}_forefoot']['clearance'])<1e-9\n"
                              '            assert '
                              "surface['shoe_region_samples'][f'{side}_heel']['clearance']>.08\n"
                              '        else:\n'
                              '            assert '
                              "state['positions'][f'{side}_toe'][2]<state['positions'][f'{side}_ankle'][2]-.15\n"
                              "    heel=surface['shoe_region_samples']['left_heel']['clearance']\n"
                              "    fore=surface['shoe_region_samples']['left_forefoot']['clearance']\n"
                              '    print(f\'{name:13s} | {state["root_position"][2]:6.3f} | {heel:+.4f} '
                              'm | {fore:+.4f} m | {surface["clearances"]["left_shoe"]:+.4f} m\')\n'
                              'for bad in (-.1,math.inf,math.nan):\n'
                              '    try: generate_foot_state(rig,0,0,bad)\n'
                              '    except ValueError: pass\n'
                              "    else: raise AssertionError('Invalid ground gap accepted')\n"
                              "print('PASS: Flat heel and forefoot mesh surfaces contact the floor')\n"
                              "print('PASS: Demi-pointe forefoot mesh contact, heel elevated')\n"
                              "print('PASS: Pointed shoe mesh has 0.15 m clearance')\n"
                              "print('PASS: Same 32-joint rig, 25 body capsules and two shoe "
                              "surfaces')\n",
 'tests/test_surface_geometry.py': '"""Checks of the active mixed surface model; no claim of '
                                   'dynamics."""\n'
                                   'import math\n'
                                   'import sys\n'
                                   'from collections import Counter\n'
                                   'from pathlib import Path\n'
                                   "sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))\n"
                                   'from kinematics import make_dancer\n'
                                   'from body_geometry import make_body_geometry\n'
                                   'from surface_geometry import body_capsules, evaluate_surface\n'
                                   'from foot_states import generate_foot_state, qx\n'
                                   'from shoe_geometry import shoe_mesh\n'
                                   'rig=make_dancer(); capsules=body_capsules(rig)\n'
                                   'p,q=rig.forward(root_position=(0,0,1))\n'
                                   'try: evaluate_surface(p,q,make_body_geometry(rig))\n'
                                   'except ValueError: pass\n'
                                   "else: raise AssertionError('Old foot capsules were silently "
                                   "included')\n"
                                   "print('PASS: Obsolete foot capsules are rejected by the active "
                                   "surface model')\n"
                                   '\n'
                                   '# Existing handstand still rests on its palms, not its shoes or '
                                   'head.\n'
                                   'def qy(degrees):\n'
                                   '    h=math.radians(degrees)/2; return '
                                   '(math.cos(h),0.,math.sin(h),0.)\n'
                                   "rot={'pelvis':qx(180),'left_shoulder':qy(135),'right_shoulder':qy(-135)}\n"
                                   'p,q=rig.forward(rotations=rot,root_position=(0,0,1))\n'
                                   's=evaluate_surface(p,q,capsules)\n'
                                   "p,q=rig.forward(rotations=rot,root_position=(0,0,1-s['minimum_clearance']))\n"
                                   's=evaluate_surface(p,q,capsules)\n'
                                   "assert all(c>=-1e-9 for c in s['clearances'].values())\n"
                                   "for side in ('left','right'): assert "
                                   "abs(s['clearances'][f'{side}_palm_pad'])<1e-9\n"
                                   "assert s['clearances']['head_volume']>.2\n"
                                   "print('PASS: Handstand keeps both palm contacts and head "
                                   "clearance')\n"
                                   '\n'
                                   '# Finite vertex positions, closed oriented topology, positive '
                                   'signed volume,\n'
                                   '# translation covariance and no floor penetration on a bounded '
                                   'angle sweep.\n'
                                   '# None of these assertions proves absence of self-intersections.\n'
                                   'def signed_volume(vertices,faces):\n'
                                   '    o=vertices[0]; total=0.\n'
                                   '    for i,j,k in faces:\n'
                                   '        a,b,c=[tuple(v[d]-o[d] for d in range(3)) for v in '
                                   '(vertices[i],vertices[j],vertices[k])]\n'
                                   '        '
                                   'cross=(b[1]*c[2]-b[2]*c[1],b[2]*c[0]-b[0]*c[2],b[0]*c[1]-b[1]*c[0])\n'
                                   '        total+=sum(a[d]*cross[d] for d in range(3))/6\n'
                                   '    return total\n'
                                   'cases=[(-35*t/60,35*t/60,0.) for t in range(61)]\n'
                                   'cases += [(-60*t/60,-10*t/60,.15) for t in range(61)]\n'
                                   'for a,m,gap in cases:\n'
                                   "    pose=generate_foot_state(rig,a,m,gap); surf=pose['surface']\n"
                                   "    for side in ('left','right'):\n"
                                   "        mesh=surf['shoes'][side]; vertices=mesh['vertices']; "
                                   "faces=mesh['faces']\n"
                                   '        assert len(vertices)==86 and len(faces)==168\n'
                                   '        assert all(math.isfinite(x) for v in vertices for x in v)\n'
                                   '        edges=Counter((u,v) for x,y,z in faces for u,v in '
                                   '((x,y),(y,z),(z,x)))\n'
                                   '        assert all(n==1 and edges[(v,u)]==1 for (u,v),n in '
                                   'edges.items())\n'
                                   '        assert signed_volume(vertices,faces)>0\n'
                                   '        for sample in (v for n,v in '
                                   "surf['shoe_region_samples'].items() if n.startswith(side+'_')):\n"
                                   '            assert '
                                   "tuple(vertices[sample['vertex_index']])==tuple(sample['position'])\n"
                                   '    shift=(1.3,-2.1,.7)\n'
                                   '    moved={n:tuple(v[i]+shift[i] for i in range(3)) for n,v in '
                                   "pose['positions'].items()}\n"
                                   '    '
                                   "translated=evaluate_surface(moved,pose['orientations'],capsules,floor_z=.7)\n"
                                   '    assert '
                                   "max(abs(surf['clearances'][k]-translated['clearances'][k]) for k in "
                                   "surf['clearances'])<1e-9\n"
                                   "print(f'PASS: {len(cases)} bounded foot states; closed, "
                                   "outward-oriented meshes and floor clearance')\n"
                                   "print('PASS: Clearance is invariant when body and floor translate "
                                   "together')\n"
                                   "print('SURFACE_GEOMETRY_SUCCESS')\n"}


def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one matching block, found {count}. No project files changed.")
    return source.replace(old, new, 1)


def load(root, name):
    path = root / name
    if not path.is_file():
        raise RuntimeError(f"Missing project file: {path}")
    return path.read_text()


def check_old_shoe(source):
    tree = ast.parse(source)
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "STATIONS" for t in n.targets)]
    expected = (
        ("hindfoot", -.028, .028, .025),
        ("hindfoot", .0, .039, .036),
        ("midfoot", .0, .042, .036),
        ("forefoot", .0, .049, .040),
        ("mtp", .0, .047, .040),
        ("toe", .0, .035, .032),
        ("toe", .028, .014, .014),
    )
    if len(assignments) != 1 or ast.literal_eval(assignments[0].value) != expected:
        raise RuntimeError("shoe_geometry.py differs from the Step 25 profile (or Step 26 is already installed). No files changed.")
    functions = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if functions != {"shoe_mesh"}:
        raise RuntimeError("Unexpected additions in shoe_geometry.py. No files changed.")


def build_plan(root):
    check_old_shoe(load(root, "src/shoe_geometry.py"))
    old_foot = ast.parse(load(root, "src/foot_states.py"))
    functions = {n.name: n for n in old_foot.body if isinstance(n, ast.FunctionDef)}
    expected_args = ["rig", "geometry", "contacts", "ankle_degrees", "mtp_degrees", "ground_gap"]
    if set(functions) != {"qx", "generate_foot_state"} or [a.arg for a in functions["generate_foot_state"].args.args] != expected_args:
        raise RuntimeError("foot_states.py differs from the expected interface. No files changed.")
    for new_name in ("src/surface_geometry.py", "tests/test_surface_geometry.py"):
        if (root / new_name).exists():
            raise RuntimeError(f"Refusing to overwrite existing new-path target: {new_name}")
    plan = dict(PAYLOADS)

    name = "src/make_pose_scene.py"
    source = load(root, name)
    for old in ("from body_geometry import make_body_geometry\n",
                "from contact import make_foot_contacts\n",
                "geometry = make_body_geometry(rig)\n",
                "contacts = make_foot_contacts()\n"):
        source = replace_once(source, old, "", name)
    source = replace_once(source, "        rig, geometry, contacts, ankle, mtp, gap", "        rig, ankle, mtp, gap", name)
    plan[name] = source

    name = "src/render_scene.py"
    source = load(root, name)
    replacements = [
        ("from body_geometry import make_body_geometry, floor_clearances\nfrom contact import make_foot_contacts, contact_positions\nfrom shoe_geometry import shoe_mesh",
         "from surface_geometry import body_capsules, evaluate_surface\nfrom shoe_geometry import shoe_mesh, STATIONS"),
        ("volumes = make_body_geometry(rig)\ncontacts = make_foot_contacts()",
         "volumes = body_capsules(rig)"),
        ('''        clearances = floor_clearances(
            positions, volumes
        )''',
         '''        surface = evaluate_surface(positions, orientations, volumes)
        clearances = surface["clearances"]'''),
        ('''        # Audit the actual visible shoe surface.
        shoe_clearances = {}

        for side in ("left", "right"):
            vertices, _ = shoe_mesh(
                positions, orientations, side
            )
            shoe_clearances[side] = min(
                vertex[2] for vertex in vertices
            )

        if min(shoe_clearances.values()) < -1e-7:
            raise ValueError(
                f"Shoe penetrates floor: {person['id']}"
            )

        points = contact_positions(
            positions, orientations, contacts
        )''',
         '''        # Floor samples are derived from the mesh; they do not
        # assert support forces or dynamic stability.'''),
        ('''            "contact_points_world": {
                n: list(xyz)
                for n, xyz in points.items()
            },
            "capsule_floor_clearances": clearances,
            "shoe_surface_floor_clearances": shoe_clearances,''',
         '''            "surface_floor_clearances": clearances,
            "shoe_region_samples": surface["shoe_region_samples"],'''),
        ('''# Render each frame from the authoritative FK state.
for truth in truth_frames:''',
         '''# Render each frame from the authoritative FK state.
maximum_mesh_clearance_error = 0.0
for truth in truth_frames:'''),
        ('''        for side in ("left", "right"):
            vertices, faces = shoe_mesh(
                person["joints_world"],
                person["orientations_world"],
                side,
            )

            obj = actors[pid][f"shoe.{side}"][0]
            mesh = obj.data

            mesh.clear_geometry()
            mesh.from_pydata(vertices, [], faces)
            mesh.update()''',
         '''        surface = evaluate_surface(
            person["joints_world"], person["orientations_world"], volumes
        )

        for side, shoe in surface["shoes"].items():
            obj = actors[pid][f"shoe.{side}"][0]
            mesh = obj.data
            mesh.clear_geometry()
            mesh.from_pydata(shoe["vertices"], [], shoe["faces"])
            mesh.update()

            # Verify the actual Blender mesh, not only Python labels.
            # These generated meshes use world-coordinate vertices and
            # identity object transforms; use matrix_world explicitly.
            rendered_minimum = min(
                (obj.matrix_world @ vertex.co).z for vertex in mesh.vertices
            )
            expected_minimum = surface["clearances"][f"{side}_shoe"]
            error = abs(rendered_minimum - expected_minimum)
            if error > 1e-6:
                raise RuntimeError(
                    f"Rendered shoe/label clearance mismatch: {pid}/{side}: {error} m"
                )
            maximum_mesh_clearance_error = max(maximum_mesh_clearance_error, error)'''),
        ('''    "schema": "dancemotion.observation.v1",''',
         '''    "schema": "dancemotion.observation.v2",
    "surface_geometry": {
        "model": "capsules_and_ballet_slipper_mesh.v1",
        "floor_z": 0.0,
        "units": "meters",
        "body_capsules": [
            {"name": v.name, "start": v.start, "end": v.end, "radius": v.radius}
            for v in volumes
        ],
        "shoe_stations": [list(station) for station in STATIONS],
        "shoe_station_fields": [
            "joint", "forward", "half_width", "upper_depth", "lower_depth"
        ],
        "shoe_radial_samples": 12,
    },'''),
        ('''print("Ground truth:", labels)''',
         '''print("Ground truth:", labels)
print("Active body surfaces/person:", len(volumes), "capsules + 2 shoe meshes")
print("Maximum Blender mesh/label clearance error:", maximum_mesh_clearance_error, "m")'''),
    ]
    for old, new in replacements:
        source = replace_once(source, old, new, name)
    start = source.find("FOOT_JOINTS = {")
    end = source.find("def make_actor(person_id):", start)
    if start < 0 or end < 0 or source.count("FOOT_JOINTS = {") != 1:
        raise RuntimeError("Cannot locate obsolete renderer-local foot filtering. No files changed.")
    source = source[:start] + source[end:]
    old = "        if replaced_by_shoe(volume):\n            continue\n\n"
    if source.count(old) != 2:
        raise RuntimeError("Expected two renderer-local foot filters. No files changed.")
    source = source.replace(old, "")
    for obsolete in ("contact_positions", "make_foot_contacts", "replaced_by_shoe",
                     "capsule_floor_clearances", "contact_points_world", "shoe_surface_floor_clearances"):
        if obsolete in source:
            raise RuntimeError(f"Obsolete production reference remains: {obsolete}")
    plan[name] = source

    name = "tests/test_scene_projection.py"
    source = load(root, name)
    replacements = [
        ('assert data["schema"] == "dancemotion.observation.v1"',
         'assert data["schema"] == "dancemotion.observation.v2"\nassert data["surface_geometry"]["model"] == "capsules_and_ballet_slipper_mesh.v1"\nassert len(data["surface_geometry"]["body_capsules"]) == 25'),
        ('    contacts = person["contact_points_world"]\n    clearances = person["capsule_floor_clearances"]',
         '    regions = person["shoe_region_samples"]\n    clearances = person["surface_floor_clearances"]'),
        ('    heel = contacts["left_heel"][2]\n    forefoot = contacts["left_forefoot"][2]',
         '    heel = regions["left_heel"]["clearance"]\n    forefoot = regions["left_forefoot"]["clearance"]'),
        ('    assert minimum >= -1e-7',
         '''    assert minimum >= -1e-7
    expected_gap = {"flat": 0.0, "demi": 0.0, "pointed": 0.15}[pid]
    assert len(clearances) == 27
    for side in ("left", "right"):
        assert abs(clearances[f"{side}_shoe"] - expected_gap) < 1e-8
    if pid == "flat":
        assert abs(heel) < 1e-8 and abs(forefoot) < 1e-8
    elif pid == "demi":
        assert heel > 0.08 and abs(forefoot) < 1e-8'''),
    ]
    for old, new in replacements:
        source = replace_once(source, old, new, name)
    plan[name] = source
    for name, content in plan.items():
        compile(content, name, "exec")
    return plan


MATH_TESTS = (
    "test_kinematics.py", "test_contact.py", "test_inversion.py",
    "test_body_geometry.py", "test_handstand.py", "test_anatomical_axes.py",
    "test_feet.py", "test_shoe_geometry.py", "test_shoe_surface.py",
    "test_foot_states.py", "test_surface_geometry.py",
)


def preflight(root, plan):
    # Copy Python source only, never datasets, video, credentials or checkpoints.
    with tempfile.TemporaryDirectory(prefix="dancemotion-step26-") as directory:
        scratch = Path(directory)
        for folder in ("src", "tests"):
            for path in (root / folder).rglob("*.py"):
                dest = scratch / path.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        for name, content in plan.items():
            path = scratch / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        for filename in MATH_TESTS:
            path = scratch / "tests" / filename
            if not path.is_file():
                raise RuntimeError(f"Required existing math test missing: {filename}")
            print(f"\n=== Preflight: {filename} ===", flush=True)
            subprocess.run([sys.executable, str(path)], cwd=scratch, check=True)
    print("\nSTEP26_PREFLIGHT_PASS", flush=True)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def apply(root, plan, originals):
    for name, old in originals.items():
        path = root / name
        current = path.read_bytes() if path.exists() else None
        if current != old:
            raise RuntimeError(f"{name} changed during preflight. Refusing to overwrite it.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = root / "data" / "source_backups" / f"step26-{stamp}"
    backup.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name, content in plan.items():
        old = originals[name]
        if old is not None:
            path = backup / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(old)
        manifest[name] = {"previously_existed": old is not None,
                          "old_sha256": digest(old) if old is not None else None,
                          "new_sha256": digest(content.encode())}
    (backup / "manifest.json").write_text(json.dumps(manifest, indent=2))
    written = []
    try:
        for name, content in plan.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False) as temporary:
                temporary.write(content.encode())
                temp_path = Path(temporary.name)
            try:
                if path.exists():
                    temp_path.chmod(path.stat().st_mode & 0o777)
                else:
                    temp_path.chmod(0o644)
                temp_path.replace(path)
                written.append(name)
            finally:
                temp_path.unlink(missing_ok=True)
            print("Updated:", name)
    except Exception:
        # Best-effort rollback of this script's changes; backups also remain.
        for name in reversed(written):
            old = originals[name]
            if old is None:
                (root / name).unlink(missing_ok=True)
            else:
                (root / name).write_bytes(old)
        raise
    print("Backup:", backup)
    print("STEP26_INSTALLED")
    print("Next: regenerate data/pose_scene.json, render, then run the scene tests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Run staged math checks; do not change project files")
    mode.add_argument("--apply", action="store_true", help="Preflight, back up and install the update")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="DanceMotion project directory")
    args = parser.parse_args()
    root = args.project.expanduser().resolve()
    if not (root / "src" / "kinematics.py").is_file():
        raise RuntimeError("Run from ~/Projects/DanceMotion or specify --project")
    plan = build_plan(root)
    originals = {name: (root / name).read_bytes() if (root / name).exists() else None for name in plan}
    print("Project:", root)
    print("Proposed source/test files:", len(plan))
    preflight(root, plan)
    if args.apply:
        apply(root, plan, originals)
    else:
        print("No project files changed. Run again with --apply to install.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"\nSTEP26_STOPPED: {exc}", file=sys.stderr)
        sys.exit(1)
