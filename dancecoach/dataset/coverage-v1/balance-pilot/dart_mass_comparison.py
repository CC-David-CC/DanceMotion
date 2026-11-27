"""Compare a half-millisecond mass draw to the matched nominal physics runs."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from hashlib import sha256
from dart_physics import HERE


def compare(folder):
    results=json.loads((folder/"results.json").read_text())
    matrix=json.loads((HERE/"dart-refined-matrix.json").read_text())
    selection=json.loads((folder/"selection.json").read_text())
    assert selection==matrix["selection"]
    output={}
    for result in results:
        action,build=result["action"],result["build"]
        nominal=matrix["actions"][action][build]
        assert result["source"]==nominal["source"]
        if "rejection" in result:
            output.setdefault(action,{})[build]=dict(admitted=False,reason=result["rejection"])
            continue
        assert result["source_sha256"]==nominal["source_sha256"]
        audit=json.loads((HERE/nominal["native_audit"]).read_text())["native_motion_check"]
        orig=HERE/audit["trial"]
        trial=HERE/result["trial"]
        model=folder/"rigs"/build/"actuated_model.xml"
        assert sha256(model.read_bytes()).hexdigest()==result["rig_sha256"]
        old=mujoco.MjModel.from_xml_path(str(orig.parent/"actuated_model.xml"))
        new=mujoco.MjModel.from_xml_path(str(model))
        assert old.opt.timestep==new.opt.timestep==matrix["timestep_s"]
        np.testing.assert_allclose(old.body_mass.sum(),new.body_mass.sum(),atol=1e-7,rtol=0)
        np.testing.assert_allclose(old.body_pos,new.body_pos,atol=1e-10,rtol=0)
        with np.load(trial/"trajectory.npz") as actual, np.load(orig/"trajectory.npz") as base:
            np.testing.assert_array_equal(actual["time_s"],base["time_s"])
            np.testing.assert_allclose(actual["generated"],base["generated"],atol=1e-8,rtol=0)
            difference=np.linalg.norm(actual["actual"]-base["actual"],axis=-1)
            loads=actual["load_N"][:,:2]
        unloaded=np.count_nonzero(loads.min(axis=1)<=0)
        assert len(loads)==result["steps"]==20400 and unloaded==result["steps"]-result["both_shoes_loaded_steps"]
        output.setdefault(action,{})[build]=dict(admitted=result["double_support_admission"],native_peak_mm=10*result["peak_error_cm"],
            native_final_mm=10*result["final_error_cm"],peak_change_from_nominal_50hz_mm=float(1000*difference.max()),
            unloaded_steps=int(unloaded),mass_kg=float(new.body_mass.sum()),rig_sha256=result["rig_sha256"],trial=result["trial"])
    assert all(set(builds)==set(matrix["actions"][action]) for action,builds in output.items())
    assert set(output)==set(selection)
    rows=[r for builds in output.values() for r in builds.values()]
    report=dict(timestep_s=matrix["timestep_s"],seed=int(folder.parent.name),admitted=sum(r["admitted"] for r in rows),
                trials=len(rows),actions=output)
    (folder/"nominal-comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["admitted"],"/",len(rows),"mass-draw executions passed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    compare(parser.parse_args().folder)
