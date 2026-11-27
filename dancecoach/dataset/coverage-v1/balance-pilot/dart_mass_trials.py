"""Replay the same five generated sources and controller while varying segment masses between runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from dart_double_support import trial
from dart_physics import HERE
from dart_prompt_check import inspect_trial
from segment_mass_profile import apply_profile


def build_rig(original, folder, seed, timestep=None):
    source = original / "actuated_model.xml"
    src = mujoco.MjModel.from_xml_path(str(source))
    tree = ET.parse(source)
    profile = apply_profile(tree, "adult-mri", src.body_mass.sum(), seed=seed)
    if timestep is not None:
        tree.find("option").set("timestep",str(timestep))
    xml = ET.tostring(tree.getroot(), encoding="utf-8")
    model = mujoco.MjModel.from_xml_string(xml.decode())
    for field in ("body_pos","geom_pos","geom_size","jnt_pos","jnt_range","actuator_forcerange"):
        np.testing.assert_allclose(getattr(model,field),getattr(src,field),atol=1e-10,rtol=0)
    assert np.max(np.abs(src.body_mass-model.body_mass)) > .01
    np.testing.assert_allclose(model.body_mass.sum(),src.body_mass.sum(),atol=1e-7)
    params=json.loads((original/"report.json").read_text())
    info={key:params[key] for key in ("body_scale","arm_ratio","arm_radius_ratio","thigh_ratio","shin_ratio","torso_ratio")}
    info.update(mass_kg=float(model.body_mass.sum()),segment_masses=profile,
                base_rig_sha256=sha256(source.read_bytes()).hexdigest(),rig_sha256=sha256(xml).hexdigest(),
                compiled_body_mass_kg=model.body_mass.tolist(),compiled_principal_inertia_kg_m2=model.body_inertia.tolist(),
                compiled_body_names=[model.body(i).name for i in range(model.nbody)])
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"actuated_model.xml"
    if path.exists() and path.read_bytes()!=xml:
        raise ValueError(f"Mass draw changed for {folder}")
    path.write_bytes(xml)
    (folder/"report.json").write_text(json.dumps(info,indent=2)+"\n")


def execute(job):
    action,row,rig,folder=job
    result=trial(row,True,True,1.,arm_detail=True,arm_start_sigma=.65,
                 contact_method="native-pressure",output_bank=folder,mass_rig=rig)
    return dict(action=action,**inspect_trial(result,action))


def main(seed, timestep=None):
    evidence=json.loads((HERE/"dart-basic-evidence.json").read_text())
    folder=HERE/"dart-mass-study"/str(seed)
    if timestep is not None:
        folder=folder/f"{round(timestep*1e6)}us"
    choice=folder/"selection.json"
    if choice.exists():
        selection=json.loads(choice.read_text())
    else:
        selection={}
        for action in evidence["action_matrix"]:
            by_source={}
            for case in evidence["cases"]:
                if case["action"]!=action:
                    continue
                for row in case["trials"]:
                    if row.get("double_support_admission"):
                        by_source.setdefault(row["source"],set()).add(row["build"])
            # Prefer the first fully qualified source; record selection before running the altered rig.
            selection[action]=min(by_source,key=lambda s:(-len(by_source[s]),s))
        folder.mkdir(parents=True,exist_ok=True)
        choice.write_text(json.dumps(selection,indent=2)+"\n")
    jobs=[]
    for action,source in selection.items():
        bank=HERE/Path(source).parents[1]
        for template in json.loads((bank/"physics.json").read_text()):
            original=Path(json.loads((HERE/template["trial"]/"report.json").read_text())["rig"])
            rig=folder/"rigs"/template["build"]
            build_rig(original,rig,seed,timestep)
            jobs.append((action,dict(template,source=source),rig,folder))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(execute,jobs))
    (folder/"results.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed",type=int)
    parser.add_argument("--timestep-us",type=int,choices=(250,500,1000),help="Use a separate take directory at this integration step")
    args=parser.parse_args()
    main(args.seed,None if args.timestep_us is None else args.timestep_us/1e6)
