"""Prepare a multi-person scene using only DanceMotion mathematics."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kinematics import make_dancer
from body_geometry import make_body_geometry
from contact import make_foot_contacts
from foot_states import generate_foot_state

rig = make_dancer()
geometry = make_body_geometry(rig)
contacts = make_foot_contacts()

# ID, world X, ankle angle, MTP angle, floor gap.
setups = [
    ("flat",    -1.55,   0,   0, 0.00),
    ("demi",     0.00, -35,  35, 0.00),
    ("pointed",  1.55, -60, -10, 0.15),
]

people = []

for pid, x, ankle, mtp, gap in setups:
    state = generate_foot_state(
        rig, geometry, contacts, ankle, mtp, gap
    )

    people.append({
        "id": pid,
        "root_position": [
            x, 0.0, state["root_position"][2]
        ],
        "local_rotations": {
            name: list(q)
            for name, q in state["local_rotations"].items()
        },
        "intent_label": pid,
    })

scene = {
    "schema": "dancemotion.scene.v1",
    "fps": 24,
    "frames": [
        {
            "frame": 1,
            "people": people,
        }
    ],
}

out = ROOT / "data" / "pose_scene.json"
out.write_text(json.dumps(scene, indent=2))

print("SCENE_DATA_SUCCESS")
print("People:", [p["id"] for p in people])
print("Joints per person:", len(rig.joints))
print("Wrote:", out)
