"""Export an admitted planted replay and render its synchronized four-camera training set."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from prompt_studio import HERE, SkinGirth, RigSkin, faces, mujoco, np, skin
from verify_planted_trials import verify
from world_reference import SLOTS


def prepare(trial, folder):
    result = verify(trial/"report.json")
    if not result["passed"]:
        raise ValueError(f"Excluded {trial}: {result}")
    folder.mkdir(parents=True, exist_ok=False)
    record = json.loads((trial/"report.json").read_text())
    source, rig = Path(record["source"]), Path(record["rig"])
    for name in ("generation.json", "motion.npz"):
        shutil.copy2(source/name, folder/name)
    shutil.copy2(rig/"actuated_model.xml", folder/"actuated_model.xml")
    shutil.copy2(trial/"trajectory.npz", folder/"trajectory.npz")
    shutil.copy2(trial/"report.json", folder/"controller-report.json")
    model = mujoco.MjModel.from_xml_path(str(folder/"actuated_model.xml"))
    shutil.copy2(rig/"report.json", folder/"rig-report.json")
    profile = json.loads((folder/"rig-report.json").read_text())
    rig_skin = RigSkin(model, articulated=True)
    girth = SkinGirth(arm=profile["arm_radius_ratio"])
    with np.load(folder/"trajectory.npz") as data:
        times = data["time_s"]
        xyz = np.empty((len(times),22,3))
        xyz[:,SLOTS] = data["actual"]
        xyz[:,13:15] = xyz[:,16:18]
        verts = [skin(p,profile["body_scale"],girth=girth,rigid_vertices=rig_skin.pose(q))
                 for p,q in zip(xyz,data["qpos"],strict=True)]
    np.savez_compressed(folder/"geometry.npz", vertices=np.asarray(verts,np.float32),
                        faces=faces, xyz=xyz, time_s=times)
    with (folder/"geometry.npz").open("rb") as geometry:
        digest = hashlib.file_digest(geometry, "sha256").hexdigest()
    check = dict(controller_trial=str(trial), physics=result,
                 admission=dict(accepted=True,target="planted_plan",geometry_sha256=digest))
    (folder/"motion-check.json").write_text(json.dumps(check,indent=2)+"\n")


def render_and_pack(out):
    blender=["blender","-b","-t","6","--python-exit-code","1","-P"]
    for room in ("studio","rehearsal"):
        subprocess.run([*blender,HERE/"render_prompt_studio.py","--","--four",out,room],check=True)
    subprocess.run([*blender,HERE/"check_prompt_studio.py","--","--four",out],check=True)
    subprocess.run([sys.executable,HERE.parent/"observer/view_count/pack.py",out,out/"training.npz"],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    out=args.output.resolve()
    prepare(args.trial.resolve(),out)
    if not args.prepare_only:
        render_and_pack(out)
