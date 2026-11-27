"""Capture rising transitions synchronously at consecutive 50 Hz physics ticks."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--descent', action='store_true')
descent = parser.parse_args().descent
if descent:
    here = here.with_name('descent')
    here.mkdir(exist_ok=True)
sys.path.insert(0, str(here.parents[1]))
from capture import capture

images = {}
for row in json.loads((here.parent/"results.json").read_text()):
    if not row["qualified"]:
        continue
    clip = f"reserved-{row['seed']}"
    src = here.parent / clip
    folder = here / clip
    folder.mkdir(exist_ok=True)
    onset = row["realized"]["intervals_s"][row["side"]][0][int(descent)]
    center = round(onset * 50)
    ticks = list(range(center-12, center+20) if descent else range(center-20, center+12))
    shots = json.loads((src/"capture/scene.json").read_text())["shots"]
    capture(folder, src/"standing-controller-50hz-d450-world-arms2x/motion.npz",
            row, camera_shots=shots, source_ticks=ticks)
    for shot in json.loads((folder/"capture/scene.json").read_text())["shots"]:
        view, tick = shot["view"], shot["tick"]
        name = hashlib.sha256(f"{clip}/{here.name}/{view}/{tick}".encode()).hexdigest()+".png"
        images[name] = dict(clip=clip, view=view, tick=tick, source_tick=shot["source_tick"])
assert len(images)==128
(here/"images.json").write_text(json.dumps(images))
