"""Render the paired free-root trials on a common clock and publish their chat citations."""
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
site = here.parents[2] / "site/6"
model = mj.MjModel.from_xml_path(str(here.parents[3] / "data/mujoco_step66/actuated_model.xml"))
rows = [r for r in json.loads((here / "swing-foot-results.json").read_text()) if "-body" not in r["trial"]]
assert len(rows) == 2 and rows[1]["trial"].startswith("swing-foot-trials/")
video = "walk-turn/first-step.mp4"
camera = mj.MjvCamera()
camera.azimuth, camera.elevation, camera.distance = 0, -5, 3.1
camera.lookat[:] = [0, .45, .85]
font = ImageFont.truetype("DejaVuSans.ttf", 15)
data = mj.MjData(model)
labels = ["Original controller", "Swing-foot feedback"]
states = []
for row in rows:
    with np.load(here / row["trial"] / "motion.npz") as run:
        mask = run["time_s"] <= 1
        states.append({k: run[k][mask] for k in ("realized_qpos", "time_s", "ground_normal_N_left_right_other")})
times = states[0]["time_s"]
np.testing.assert_allclose(times, np.arange(1, 51) / 50)
np.testing.assert_array_equal(times, states[1]["time_s"])
with mj.Renderer(model, 240, 320) as renderer, subprocess.Popen([
    "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x310",
    "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    str(site / video)], stdin=subprocess.PIPE) as encoder:
    for i, t in enumerate(times):
        frame = Image.new("RGB", (640, 310), "#16232b")
        draw = ImageDraw.Draw(frame)
        for j, run in enumerate(states):
            data.qpos[:] = run["realized_qpos"][i]
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            x = j * 320
            frame.paste(Image.fromarray(renderer.render()), (x, 30))
            draw.text((x + 8, 5), labels[j], font=font)
            load = run["ground_normal_N_left_right_other"][i, 1]
            draw.text((x + 8, 277), f"{t:.2f} s    Right sole {load:.0f} N", font=font)
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("Encoding failed")

session = "First right step, original controller and swing-foot feedback on the standard walking rig"
events = []
for row, label, key in zip(rows, labels, ("original", "feedback")):
    for kind in ("load", "placement"):
        t = row["first_right_sole_load_s"] if kind == "load" else .2
        details = (dict(first_sampled_right_sole_load_over_1N_s=t) if kind == "load" else
                   dict(requested_right_ankle_cm_ahead_of_hip=round(100 * row["right_ankle_forward_of_hip_at_0_2_s_m"]["source_resized"], 1),
                        simulated_right_ankle_cm_behind_hip=round(-100 * row["right_ankle_forward_of_hip_at_0_2_s_m"]["realized"], 1)))
        events.append(dict(id=f"walk-first-step-{key}-{kind}", session=session, subject="standard rig",
                           label=label + (" first right sole loading" if kind == "load" else " right ankle placement"),
                           video=video, start_s=round(t-.02, 2), end_s=t, simulation_time_s=t,
                           producer="MuJoCo paired free-root trials at 50 Hz", trial=row["trial"],
                           uncertainty="Contact onset between samples is unknown. One synthetic motion.", **details))
path = site / "events.json"
record = json.loads(path.read_text())
record["events"] = [e for e in record["events"] if e["session"] != session] + events
path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
