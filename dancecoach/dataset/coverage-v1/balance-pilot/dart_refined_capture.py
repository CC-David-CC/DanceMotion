"""Render matched eight-camera captures for the admitted half-millisecond matrix on llm-60."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

import numpy as np

from dart_capture import prepare
from dart_camera_loads import pack as pack_intervals
from dart_surface_fit_check import check as check_surfaces


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
CHECKOUT = "dancecoach-motion/dart-render"
BASE = HERE.relative_to(REPO)
RENDER = BASE.parent / "render_shard.sh"
INDEX = BASE / "dart_capture_index.py"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_join(folder, trial, row):
    inventory = read(folder/"inventory.json")
    assert inventory["controller_trial"] == str(trial.relative_to(HERE))
    assert inventory["source_sha256"] == row["source_sha256"]
    assert inventory["rig_sha256"] == digest(trial.parent/"actuated_model.xml")
    assert inventory["pack_sha256"] == digest(folder/"training.npz")
    for name in ("trajectory.npz", "native-poses.npz", "plan.npz"):
        assert digest(trial/name) == digest(folder/name)
    with np.load(folder/"training.npz") as pack, np.load(trial/"trajectory.npz") as physical:
        np.testing.assert_array_equal(pack["xyz"], physical["actual"])
        np.testing.assert_array_equal(pack["time_s"], physical["time_s"])
        cv = pack["cv"]
        moving = np.max(np.abs(cv - cv[:, :1]), axis=(1,3,4)) > 1e-5
        for room in moving:
            np.testing.assert_array_equal(room, moving[0])
        cameras = pack["cameras"].tolist()
        return dict(inventory= str((folder/"inventory.json").relative_to(HERE)),
                    native_trial=inventory["controller_trial"], source_sha256=row["source_sha256"],
                    split_group=inventory["split_group"], images=inventory["images"],
                    physics_states=row["steps"]+1, frames=inventory["frames_per_camera"],
                    joints=inventory["physical_landmarks_per_exposure"], rooms=inventory["rooms"],
                    fixed_cameras=[n for n,m in zip(cameras,moving[0]) if not m],
                    moving_cameras=[n for n,m in zip(cameras,moving[0]) if m])


def capture(job):
    action, build, row = job
    assert row["admitted"]
    audit = HERE / row["native_audit"]
    trial = HERE / read(audit)["native_motion_check"]["trial"]
    folder = HERE / Path(row["source"]).parts[0] / "rig-skin-captures" / ("capture-eight-500us-"+build)
    if not (folder/"motion-check.json").exists():
        prepare(trial, folder)
    head=read(folder/"motion-check.json")["head_surface"]
    assert head["max_crown_difference_m"]<.01
    surface_fit=check_surfaces(folder)
    for key in ("min_hand_extension_past_physical_hand_along_wrist_to_fingertip_m","max_hand_extension_past_physical_hand_along_wrist_to_fingertip_m"):
        if max(map(abs,surface_fit[key]))>=.01:
            raise ValueError(f"Hand reach differs from the physical rig for {folder}")
    relative = folder.relative_to(REPO)
    remote = f"llm-60:{CHECKOUT}/{relative}/"
    if not (folder/"inventory.json").exists() or not (folder/"training.npz").exists():
        inputs = ["actuated_model.xml","controller-report.json","generation.json","generator-manifest.json","geometry.npz",
                  "motion-check.json","motion.npz","native-poses.npz","plan.npz","trajectory.npz"]
        subprocess.run(["rsync","-a","--mkpath",*[str(folder/name) for name in inputs],remote],check=True)
        args = [str(RENDER),str(relative),"0","8"]
        index = [".venv/bin/python",str(INDEX),str(relative)]
        subprocess.run(["ssh","llm-60",f"cd {CHECKOUT} && bash {shlex.join(args)} && {shlex.join(index)}"],check=True)
        subprocess.run(["rsync","-a","--include=*/","--include=inventory.json","--include=training.npz",
                        "--include=view-quality.json","--include=capture-check.json","--include=joint-view-labels.npz",
                        "--exclude=*","--prune-empty-dirs",remote,str(folder)+"/"],check=True)
    summary = check_join(folder, trial, row)
    summary["head_surface"]=head
    summary["surface_fit"]=surface_fit
    native_intervals = audit.with_name(audit.stem+"-camera-intervals.npz")
    if not native_intervals.exists():
        pack_intervals(row)
    copyfile(native_intervals,folder/"camera-intervals.npz")
    subprocess.run(["rsync","-ac",str(folder/"camera-intervals.npz"),remote],check=True)
    remote_hash=subprocess.check_output(["ssh","llm-60","sha256sum "+shlex.quote(f"{CHECKOUT}/{relative}/camera-intervals.npz")],text=True).split()[0]
    assert remote_hash==digest(native_intervals)
    summary["camera_interval_sha256"]=remote_hash
    wrist_script=BASE/"dart_wrist_surface.py"
    subprocess.run(["ssh","llm-60",f"cd {CHECKOUT} && export OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/.venv/lib/python3.14/site-packages && "+
                    shlex.join(["blender","-b","--python-use-system-env","-t","2","--python-exit-code","1","-P",str(wrist_script),"--",str(relative)])+
                    " > "+shlex.quote(str(relative/"wrist-surfaces.log"))+" 2>&1"],check=True)
    subprocess.run(["rsync","-a","--include=*/","--include=wrist-surfaces.json","--include=wrist-surfaces.npz",
                    "--exclude=*","--prune-empty-dirs",remote,str(folder)+"/"],check=True)
    surface=read(folder/"wrist-surfaces.json")
    for room,result in surface["rooms"].items():
        assert result["archive_sha256"]==digest(folder/room/"wrist-surfaces.npz")
    summary["wrist_surface_report"]=str((folder/"wrist-surfaces.json").relative_to(HERE))
    print(action,build,summary["images"],flush=True)
    return action,build,summary


def main(workers):
    matrix = read(HERE/"dart-refined-matrix.json")
    subprocess.run(["rsync","-aR",str(BASE/"dart_wrist_surface.py"),"dancecoach/fixtures/cesium-man/skin.npz",
                    f"llm-60:{CHECKOUT}/"],cwd=REPO,check=True)
    jobs = [(action,build,matrix["actions"][action][build])
            for action in ("raise-left","raise-right","stand","open-arms","right-wave")
            for build in ("mri-small","mri-baseline","mri-large")]
    results={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for action,build,result in pool.map(capture,jobs):
            results.setdefault(action,{})[build] = result
    captures=[r for builds in results.values() for r in builds.values()]
    assert len(captures)==matrix["totals"]["admitted"]
    for builds in results.values():
        assert len({r["split_group"] for r in builds.values()}) == 1
    summary=dict(timestep_s=matrix["timestep_s"],capture_hz=50,skin="physical crown, wrist-driven hands and articulated feet",
                 source_count=len({r["source_sha256"] for r in captures}),executions=len(captures),
                 images=sum(r["images"] for r in captures),joint_projections=sum(r["images"]*r["joints"] for r in captures),
                 actions=results)
    (HERE/"dart-rig-skin-captures.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    main(parser.parse_args().workers)
