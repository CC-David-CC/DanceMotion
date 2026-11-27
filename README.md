# DanceMotion and DanceCoach

DanceMotion generates dancer motion, qualifies free-standing simulated performances in MuJoCo, and captures synchronized Blender views with known 3D geometry. DanceCoach uses those recordings to study what a camera can recover and what an evidence-linked coach can say about a rehearsal.

[Try the numbered DanceCoach demos](https://arpa.net.ai/dancecoach/0/) · [DanceMotion viewer](https://arpa.net.ai/dancemotion/) · [Research roadmap](plans/dancecoach-parent.md) · [Project status and experiment log](plans/dancecoach-status.md)

## Start on your own machine

Clone this repository. With Python 3.14 and uv, the following commands run from the repository root on Linux or macOS. No SSH access, model-provider account, camera, or GPU is required for this example.

```sh
git clone https://github.com/CC-David-CC/DanceMotion.git
cd DanceMotion
uv venv --python 3.14
uv pip install -r dancecoach/requirements-dev.txt
.venv/bin/python tests/test_kinematics.py
.venv/bin/python examples/wrist-raise/coverage.py
.venv/bin/python examples/wrist-raise/experiment.py
.venv/bin/python examples/wrist-raise/experiment.py --train /tmp/dancecoach-refit.npz
```

Use a new output filename for each refit. Both model commands check a saved 18-frame prediction trace. The two physical raises peak above shoulder level, while this baseline predicts both below it. Reproducing the failure gives contributors a known starting point for improving joint localization.

The 85 synthetic sample packs under `examples/wrist-raise/samples/` retain every tenth synchronized exposure from the 50 Hz release (5 Hz), both rooms, available camera views, calibrated projections, world positions, and image labels. The example refits on 37 training shards (11,608 RGB images). The original release manifest supplies the split, source, and full-pack SHA-256. Preserve its split groups when evaluating improvements. See [the full-rate dataset specification](dancecoach/dataset/coverage-v1/DATASET.md). The [earlier CNN bundle](models/step72/README.md) includes three checkpoints, model provenance, a sample image, and expected predictions.

### Reproduce a physics trial on CPU

From the repository root, use the environment created above. Install the tested MuJoCo version while online. The replay and wrist-baseline training then run offline with the files in this clone.

```sh
uv pip install --python .venv/bin/python mujoco==4.0.1
.venv/bin/python dancecoach/dataset/coverage-v1/balance-pilot/dip-prompt-e638a1dadde843954a19/physics/mri-small/261140051-3/contact-guide-source-fitted-start/replay_opening.py
```

The replay checks 600 physics steps against the published landmark errors and sole loads. Expected output is `Verified 600 steps. Peak 25.226 mm at right_hip, 0.600 s.` Both feet remained supported. The trial exceeded the 10 mm tracking threshold and serves as a baseline for controller improvements.

## Run the pages locally

```sh
.venv/bin/python restore/site_assets.py 1
.venv/bin/python -m uvicorn dancecoach.dev_app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/dancecoach/1/ for the first replay or /dancecoach/0/ for the index. Use a different page number to retrieve its published assets, or `all` for the complete asset manifest. Downloads are verified against recorded SHA-256 hashes. This requires the public demo host. Private take state defaults to your user's local state directory. The hosted LLM chat and room inference services need their own model servers; the local server alone provides the page sources, media routes and API implementation. Individual deployment and training experiments have additional requirements, including Blender, MuJoCo, PyTorch or model downloads.

For replacement-machine setup, the active parent objective, and the current controller milestone, see the [workspace restart guide](docs/resume-dancecoach.md).

## Where to work

| Area | Starting point |
|---|---|
| Skeleton, geometry, projection, scene and motion checks | [Core sources](src/) and [tests](tests/) |
| Text-to-motion generation and physics qualification | [Kimodo pilot](DanceMotion-Kimodo-Pilot/README.md), [MotionGPT work](dancecoach/motiongpt/), [dataset pipelines](dancecoach/dataset/) |
| Camera perception and fusion | [Observers](dancecoach/observer/) and [runnable wrist experiment](examples/wrist-raise/experiment.py) |
| Phone recorder, replay, API, and session evidence | [Numbered pages](dancecoach/site/), [API](dancecoach/reference_api.py), [private take storage](dancecoach/takes_api.py), [live room](dancecoach/live_room.py) |
| Historical work and full-resolution restore | [Historical workspace guide](docs/historical-workspace.md), [restore script for authorized hosts](restore/run.sh) |

Historical scripts may use original machine paths or expect native Blender scenes, full-rate renders, licensed model downloads, and large intermediate archives. The public sample and the documented development commands run independently of those machines. Personal recordings, server state, keys, and third-party gated weights are outside this checkout.

## Contribute

Fork this repository, create a topic branch, make your changes, run the relevant check, and open a pull request against `main`. For perception changes, include the input split, coverage, and errors on held-out performances. For website changes, name the page and the browser interaction you exercised. Direct pushes require collaborator access from the repository owner.

For a native physics example, [the baseline left raise](dancecoach/dataset/planted-capture/raise-left-01/) includes its MuJoCo XML, generated motion, executed trajectory, geometry, 50 Hz camera pack, and qualification reports. [Example Blender scenes](scenes/) include an articulated dancer, handstand, lighting study, and multi-dancer stage.
