"""Check support feasibility and simulate every kinematically qualified trunk-guided proposal."""
import argparse
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import mujoco as mj
import numpy as np

from omni_alignment import HERE, MOTION,run
from omni_support_wrench import assess
from omni_timing_check import markers


def inspect(relative,output):
    clip=HERE/relative
    metadata=json.loads((clip/"generation.json").read_text())
    parent=HERE/metadata["parent_motion"]
    assert sha256(parent.read_bytes()).hexdigest()==metadata["parent_sha256"]
    folder=output/clip.name
    src=folder/"source"
    src.mkdir(parents=True,exist_ok=True)
    window=slice(metadata["first_parent_frame"],metadata["first_parent_frame"]+metadata["frames"])
    with np.load(parent) as raw,np.load(clip/"motion.npz") as excerpt:
        xyz=excerpt["positions_y_up"]
        np.testing.assert_array_equal(raw["positions_y_up"][window],xyz)
        np.savez_compressed(src/"motion.npz",positions_y_up=xyz,features=raw["features"][window])
    (src/"generation.json").write_text(json.dumps(metadata,indent=2)+"\n")
    calibration=json.loads((HERE/"omni-alignment/neutral-head.json").read_text())
    previous=json.loads((HERE/"omni-alignment/results-chest0.6.json").read_text())[0]
    rig=MOTION/previous["controllers"]["neck_and_chest"]["trial"]
    dest=folder/"ik-contacts-head"
    run(rig,src,dest,planted=True,source_stance=False,feedback=False,lqr=False,center=False,cartesian=True,
        motion_contacts=True,head_calibration=calibration["neutral_ray"])
    rig_xml=rig/"actuated_model.xml"
    model=mj.MjModel.from_xml_path(str(rig_xml))
    t=np.arange(len(xyz))/metadata["fps"]
    side=clip.parent.name.split("-")[0]
    free=int(side=="left")
    spans=markers(t,xyz[:,[7+free,10+free],1],1/metadata["fps"])["spans_s"]
    hold=max(spans,key=lambda v:v[1]-v[0])
    with np.load(dest/"trajectory.npz") as a:
        checks=assess(model,a["source_qpos"],t,side,hold)
        other=int((a["load_N"][:,2]>0).sum())
    metrics=json.loads((dest/"report.json").read_text())
    return dict(source=relative,rig_sha256=sha256(rig_xml.read_bytes()).hexdigest(),source_hold_s=hold,
                support_checks=checks,peak_fit_cm=metrics["fit"]["peak_cm"],peak_sim_error_cm=metrics["tracking"]["peak_cm"],
                sole_only_steps=metrics["sole_only_steps"],nonsole_floor_steps=other,steps=metrics["steps"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank",choices=["trunk","feedback","advance"],default="trunk")
    bank=parser.parse_args().bank
    output=HERE/f"omni-{bank}-physics"
    output.mkdir(exist_ok=True)
    records=json.loads((HERE/f"omni-{bank}-excerpts/screen.json").read_text())["candidates"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(partial(inspect,output=output),records))
    (output/"verification.json").write_text(json.dumps(rows,indent=2)+"\n")
