# DanceMotion

DanceMotion is a research workspace for procedural dancer geometry, motion,
Blender scenes and renders, and staged MuJoCo experiments. The repository
preserves the current source, scene files, experiment inputs, results, and
step-specific tools. There is no single command that runs every experiment;
use the instructions for the particular step you want to reproduce.

## Clone and access

The Box Git repository is private and hosted on the owner's network. A
collaborator needs an authorized Box Git account and repository access before
cloning. Ask the owner for the current SSH host address and key-verification
details if the `box-git` SSH name does not resolve on your network.

The documented checkout location is `~/Projects/DanceMotion` because some
historical instructions use that path:

The clone command below uses the owner's account name. If the owner provisions
a separate Box Git account for you, substitute that account name. Do not share
private SSH keys.

```bash
mkdir -p ~/Projects
git clone --branch main \
  dflanag3@box-git:/srv/data/git/DanceMotion.git \
  ~/Projects/DanceMotion
cd ~/Projects/DanceMotion
git status --short --branch
```

Allow at least 10 GB of free disk space for the checkout and Git history, plus
additional room for new environments and generated results. The tracked
working files currently occupy about 4.2 GB; the Git history occupies about
3.1 GiB. `.uv-cache`, virtual environments, Python bytecode, and editor/test
caches are excluded because they can be regenerated.

## Project layout

- `src/` — shared geometry, kinematics, motion, scene, and rendering code.
- `scenes/` — Blender `.blend` scenes and source scene files.
- `data/` — motion inputs, reports, simulation records, checkpoints, and
  experiment outputs.
- `renders/` — generated visual results.
- `tools/<step>/` — step-specific programs, fixtures, runners, and detailed
  `README.md` files.
- `docs/` — design notes and historical step documentation.
- `tests/` — shared checks; step-specific checks are also under `tools/`.

## Runtime requirements

Install runtime software separately from this checkout. Requirements vary by
workflow; there is no single project-wide Python requirements file or lockfile.

- **Blender workflows:** Blender **5.0.1** is the documented version for the
  recent capture and inspection steps. Code that imports `bpy` must run through
  Blender, which supplies `bpy`; installing `bpy` into system Python is not a
  substitute. To open a checked-in scene:

  ```bash
  blender --disable-autoexec scenes/first_dancer.blend
  ```

- **MuJoCo workflows:** the documented native setup targets Linux x86-64,
  CPython **3.14**, `uv`, and MuJoCo **3.14.0**. Later MuJoCo steps reuse the
  project-local environment created under `tools/mujoco_step34/.venv/`.
  The `.venv` and its package cache are not stored in Git.

- **Other Python workflows:** follow the relevant step README for its Python,
  Blender, and package requirements. Some geometry and data utilities use only
  the Python standard library; others use Blender or MuJoCo APIs.

Check the tools available on your machine before starting a workflow:

```bash
python3 --version
uv --version
blender --version
```

## Create the MuJoCo environment

Run this once from the project root on a compatible Linux x86-64 machine with
CPython 3.14 and `uv` installed. It creates only the ignored project-local
environment and downloads the pinned MuJoCo wheel and its Python dependencies
from PyPI. It does not change system Python or install system packages.

```bash
cd ~/Projects/DanceMotion
test ! -e tools/mujoco_step34/.venv
UV_PYTHON_DOWNLOADS=never uv --no-config venv \
  --python "$(command -v python3)" \
  tools/mujoco_step34/.venv
uv --no-config pip install \
  --python tools/mujoco_step34/.venv/bin/python \
  --index-url https://pypi.org/simple \
  --only-binary :all: \
  'mujoco==3.14.0'
```

If the project-local `.venv` already exists, use it and skip the creation
commands. Do not delete an existing environment just to repeat setup.

The checked-in Step 34 results already occupy `data/mujoco_step34/`, so
`tools/mujoco_step34/run.sh` intentionally refuses to repeat that original run.
To reproduce the pose bridge, keep the existing result and choose a new output
name:

```bash
tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step34/pose_bridge.py \
  --project "$PWD" \
  --source data/phrase_step33.json \
  --report data/phrase_step33_inspection_rechecked_report.json \
  --output-name mujoco_step34_reproduction
```

Use a different output name if that destination already exists. The Step 34
README documents the probe's scope and expected inputs. Later MuJoCo workflows
name their own prerequisites and runners in `tools/mujoco_step*/README.md`.

## Choose and run a workflow

1. Start at the README for the target step under `tools/`, or the corresponding
   file under `docs/` for older work.
2. Check the stated input checkpoint, software versions, output paths, and
   whether the step installs or replaces any source files.
3. Run commands from the project root unless the step says otherwise. Use the
   provided runner when its preconditions hold.
4. Preserve existing data and renders. Many runners intentionally stop when an
   output already exists; use a new output name or a separate Git worktree for
   a new experiment instead of deleting prior results.

The `tools/` folders already contain the checked-in step programs and fixtures.
Historical instructions may also describe extracting a package from
`~/Downloads/`; do not unpack an old package over an existing `tools/` folder.
Some historical documents and observation contracts contain the original
`~/Projects/DanceMotion` path. If you clone elsewhere, update those paths when
following the affected instructions. Each step README is authoritative for its
own test and execution commands; there is no all-steps test or run command.
