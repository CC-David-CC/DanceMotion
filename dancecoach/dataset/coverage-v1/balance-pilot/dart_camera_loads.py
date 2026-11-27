"""Join the 50 Hz camera clock to the native impulses and work between consecutive exposures."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(row):
    audit_file = HERE / row["native_audit"]
    report = json.loads(audit_file.read_text())
    trial = HERE / (row["trial"] if "trial" in row else report["native_motion_check"]["trial"])
    native_file = audit_file.with_suffix(".npz")
    with np.load(native_file) as data:
        states,steps = data["states"],data["steps"]
    with np.load(trial/"native-poses.npz") as data:
        native_times = data["time_s"]
    with np.load(trial/"trajectory.npz") as data:
        times,loads = data["time_s"],data["load_N"]
    dt=report["timestep_s"]
    edges=np.rint(times/dt).astype(int)
    count=np.diff(edges)
    assert edges[0]==0 and edges[-1]==len(steps)==len(states)-1==len(native_times)-1
    assert np.all(count==round(.02/dt))
    np.testing.assert_allclose(count*dt,.02,atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.diff(native_times),dt,atol=1e-11,rtol=0)
    np.testing.assert_allclose(times,native_times[edges],atol=1e-9,rtol=0)
    np.testing.assert_allclose(steps[:,9:11],loads[:,:2],atol=1e-8,rtol=0)
    # Each native step advances state i to i+1. Its impulses belong to that interval.
    window=steps.reshape(len(count),count[0],-1)
    external=window[:,:,:3].sum(axis=1)
    angular=window[:,:,3:6].sum(axis=1)
    work=window[:,:,6:9].sum(axis=1)
    change=np.diff(states[edges],axis=0)
    gravity=np.fromstring(ET.parse(Path(json.loads((trial/"report.json").read_text())["rig"])/"actuated_model.xml").find("option").attrib["gravity"],sep=" ")
    assert gravity.shape==(3,)
    weight=report["total_mass_kg"]*gravity
    ground=external-(count*dt)[:,None]*weight
    shoe_impulse=window[:,:,9:11].sum(axis=1)*dt
    # The horizontal ground plane and sole-only contacts make total normal impulse equal vertical floor impulse.
    np.testing.assert_allclose(ground[:,2],shoe_impulse.sum(axis=1),atol=1e-9,rtol=0)
    linear_residual=change[:,:3]-external
    angular_residual=change[:,3:6]-angular
    energy_residual=change[:,6]-work.sum(axis=1)
    np.testing.assert_allclose(linear_residual.sum(axis=0),report["linear_Ns"]["final_residual"],atol=1e-9,rtol=0)
    np.testing.assert_allclose(angular_residual.sum(axis=0),report["angular_about_world_origin_Nms"]["final_residual"],atol=1e-9,rtol=0)
    np.testing.assert_allclose(energy_residual.sum(),report["work_J"]["residual"],atol=1e-9,rtol=0)
    out=audit_file.with_name(audit_file.stem+"-camera-intervals.npz")
    np.savez_compressed(out,source_sha256=row["source_sha256"],native_audit_sha256=digest(native_file),
        frame_start=np.arange(len(count)),frame_end=np.arange(1,len(times)),time_start_s=times[:-1],time_end_s=times[1:],
        native_step_start=edges[:-1],native_step_stop=edges[1:],gravity_m_s2=gravity,mass_kg=report["total_mass_kg"],
        shoe_sides=["left","right"],shoe_normal_impulse_Ns=shoe_impulse,
        shoe_mean_normal_force_N=shoe_impulse/(count*dt)[:,None],shoe_min_normal_force_N=window[:,:,9:11].min(axis=1),
        ground_impulse_world_Ns=ground,external_impulse_world_Ns=external,delta_linear_momentum_Ns=change[:,:3],
        external_angular_impulse_about_world_origin_Nms=angular,delta_angular_momentum_Nms=change[:,3:6],
        work_terms=["actuator","passive","constraint"],work_J=work,delta_mechanical_energy_J=change[:,6],
        linear_residual_Ns=linear_residual,angular_residual_Nms=angular_residual,energy_residual_J=energy_residual)
    return dict(file=str(out.relative_to(HERE)),sha256=digest(out),controller_trial=str(trial.relative_to(HERE)),
                source_sha256=row["source_sha256"],intervals=len(count),loaded_native_steps=row["both_loaded"],
                minimum_20ms_left_right_mean_N=(shoe_impulse/(count*dt)[:,None]).min(axis=0).tolist(),
                max_interval_linear_residual_Ns=float(np.linalg.norm(linear_residual,axis=1).max()),
                max_interval_angular_residual_Nms=float(np.linalg.norm(angular_residual,axis=1).max()),
                max_interval_energy_residual_J=float(abs(energy_residual).max()))


def main():
    rows=json.loads((HERE/"dart-refined-matrix.json").read_text())["actions"]
    results={a:{b:pack(r) for b,r in builds.items()} for a,builds in rows.items()}
    total=sum(r["intervals"] for builds in results.values() for r in builds.values())
    path=HERE/"dart-refined-camera-loads.json"
    path.write_text(json.dumps(dict(intervals=total,
        clock="Interval i runs from exposure i to exposure i+1. Native steps [start, stop) advance the first state to the second. The first exposure has no preceding interval.",
        source="MuJoCo native contact, momentum and actuator/passive/constraint work audit",actions=results),indent=2)+"\n")
    print(total,"camera-clock intervals")


if __name__=="__main__":
    main()
