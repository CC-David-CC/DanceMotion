"""Build the offline five-motion review from verified movies and measured rig trajectories."""
from argparse import ArgumentParser
from html import escape
import json
from pathlib import Path

import numpy as np

from dart_camera_fidelity import BUILDS

HERE=Path(__file__).resolve().parent


def build(matrix,output):
    actions=json.loads(matrix.read_text())["actions"]
    movies=json.loads((output/"replays.json").read_text())["actions"]
    pages={}
    for action in ("stand","raise-left","raise-right","open-arms","right-wave"):
        rows=[]
        for body in BUILDS:
            folder=(HERE/actions[action][body]["inventory"]).parent
            inv=json.loads((folder/"inventory.json").read_text())
            prompt=json.loads((folder/"generation.json").read_text())["prompt"]
            with np.load(folder/"geometry.npz") as geometry:
                names=geometry["joint_names"].tolist()
                xyz=geometry["xyz"]
                metric=None
                if action.startswith("raise-"):
                    wrist=names.index(action.split("-")[1]+"_wrist")
                    metric=xyz[:,wrist,2]-geometry["visual_crown_z_m"]
                    label="Wrist above visible crown"
                elif action=="open-arms":
                    metric=np.linalg.norm(xyz[:,names.index("left_wrist")]-xyz[:,names.index("right_wrist")],axis=1)
                    label="Wrist separation"
                elif action=="right-wave":
                    metric=xyz[:,names.index("right_wrist"),2]-xyz[:,names.index("right_elbow"),2]
                    label="Right wrist above elbow"
                row=dict(rig=body.removeprefix("mri-"),peak_mm=10*inv["peak_error_cm"],final_mm=10*inv["final_error_cm"])
                if metric is not None:
                    tick=int(metric.argmax())
                    row.update(label=label,max_cm=float(100*metric[tick]),time_s=float(geometry["time_s"][tick]))
            rows.append(row)
        pages[action]=dict(prompt=prompt,movie=movies[action]["file"],rigs=rows)
    choices="".join(f'<option value="{action}">{escape(title)}</option>' for action,title in
        (("stand","Stand"),("raise-left","Left raise"),("raise-right","Right raise"),("open-arms","Open arms"),("right-wave","Two right-hand waves")))
    data=json.dumps(pages,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    page=(HERE/"dart_replay_gallery.html").read_text().replace("<!--CHOICES-->",choices).replace("<!--DATA-->",data)
    (output/"index.html").write_text(page)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("matrix",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    build(args.matrix,args.output)
