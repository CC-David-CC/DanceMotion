# DanceMotion — Step 64: three-dancer attribution

**Step 63 is complete: its native return was reviewed and you approved the atlas.** Continue with this new experiment on `codiserver`, inside `/home/dflanag3/Projects/DanceMotion`.

Step 64 adds a third actor to the accepted two-person arrangement, captures **three original timestamps through four unchanged fixed cameras**, and measures which person first obstructs two persistent surface targets. It produces **12 native RGB images**. The two eastern cameras should have different blockers; the western cameras should supply complementary exposure.

## Download, install, and run

Save **`DanceMotion-Step64-Three-Dancer-Attribution.zip`** in `~/Downloads`, then run:

```bash
cd /home/dflanag3/Projects/DanceMotion

python3 - <<'PY'
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import shutil
import stat

archive = Path.home() / "Downloads" / "DanceMotion-Step64-Three-Dancer-Attribution.zip"
destination = Path("tools/attribution_step64")
if destination.exists() or destination.is_symlink():
    raise SystemExit("tools/attribution_step64 already exists; preserve it and report that result.")
with ZipFile(archive) as bundle:
    members = bundle.infolist()
    paths = set()
    for member in members:
        name = member.filename
        path = PurePosixPath(name)
        parts = name.rstrip("/").split("/")
        kind = stat.S_IFMT(member.external_attr >> 16)
        if (not name or path.is_absolute() or "\\" in name
                or any(part in ("", ".", "..") for part in parts)
                or kind not in (0, stat.S_IFREG, stat.S_IFDIR)
                or path in paths):
            raise SystemExit("Unsafe or duplicate archive member: " + name)
        paths.add(path)
    if PurePosixPath("run.py") not in paths:
        raise SystemExit("Expected the Step64 package files at the ZIP root.")
    destination.mkdir(parents=True, exist_ok=False)
    for member in members:
        target = destination.joinpath(*PurePosixPath(member.filename).parts)
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
print("Installed:", destination.resolve())
PY

python3 -B tools/attribution_step64/run.py --project .
```

Use the existing Python environment and **Blender 5.0.1** on `PATH`. The runner installs no dependencies or weights. It uses the current project implementations directly; historical installers are not part of this run.

The new scene contains all **1,401 original timestamps** for all three actors. Native scene creation and readback therefore check **4,203 person-states**, although only 12 images are rendered. Commands print progress and retain their logs. Allow the inspection, capture, native mesh extraction, and ray rechecking passes to finish.

Expected completion markers:

```text
THREE_DANCER_ATTRIBUTION_SMOKE_VERIFIED
STEP64_RETURN_PACKAGE_CREATED .../data/attribution_step64_return.zip
STEP64_REVIEW .../renders/attribution_step64/index.html
```

## Open the review and return the result

```bash
python3 - <<'PY'
from pathlib import Path
import webbrowser

page = Path("renders/attribution_step64/index.html").resolve()
if not page.is_file():
    raise SystemExit("The Step64 review has not completed.")
print(page)
if not webbrowser.open(page.as_uri()):
    print("Open the printed page through your usual desktop/browser access to this project.")
PY
```

On a headless shell, use your usual browser access to the project or copy the review with its image directories while preserving their relative paths. The HTML references the original PNG files; copying the HTML alone omits those images.

Check the following in the **new Step 64** review:

- The raw views contain the intended three actors, with plausible image overlap from the eastern cameras and clearer complementary views from the west.
- The `L` and `T` markers correspond to the right lower-leg and upper-torso **material samples on `dancer_003`**. Green dots indicate measured exposure; amber rings show the projected target even when a different surface appears there in RGB. These are supervisor overlays, not detected pixels or model predictions.
- The first-blocker table names `dancer_002` in `room_NE` and `dancer_001` in `room_SE` for both locked samples.
- **East only** and **None** supply no exposure for those two locked samples. **West only** supplies the measured complementary evidence. Camera selection leaves complete truth at **3 people / 96 joints** and does not rewrite any camera's original classification.
- The torso sample's supporting western view switches from `room_NW` at frames 701 and 749 to `room_SW` at frame 797. The leg sample remains exposed in both western views.

Return **`data/attribution_step64_return.zip`** and a brief description of what you saw.

If the runner stops, return **`data/attribution_step64_failure_return.zip`**, when created, plus the final terminal lines. A failure preserves the available logs and partial outputs. The runner does not automatically retry, alter the frozen witnesses, or relax checks. If an output already exists, preserve it and return the existing completion/failure evidence instead of deleting it to repeat the experiment.

## Exact scope

| Item | Step 64 |
| --- | --- |
| Actor instances | 3 |
| Distinct retained source performances | 2, from the same parent experiment |
| Original frames | 701, 749, 797 |
| Approximate recorded times | 7.00 s, 7.48 s, 7.96 s; exact stored values remain in the records |
| Fixed cameras | `room_NE`, `room_NW`, `room_SW`, `room_SE` |
| New native RGB images | 12 |
| Complete joint targets per world timestamp | 96 |
| Joint projections and first-surface queries | 1,152 |
| Persistent material sample identities | 1,242 |
| Material-surface queries | 14,904 |
| Fresh evaluated-mesh snapshots | 3 |
| Camera-subset coverage audits | 48: all 16 subsets at each of 3 timestamps |
| Locked witness records | 24: 2 samples × 3 times × 4 cameras |
| Locked state / first-owner comparisons | 24 of each, 48 scalar comparisons |

The first two actors retain every accepted source state and their original XY placements: `[0,-1.2]` and `[0,1.2]`. The third actor replays `whole_left_1000hz` at `[-2.1142857142857143,0]`. Its new scene identity is distinct from the source recording identity. Source rotations, original root Z, stored timing, and the shared stage remain unchanged.

This creates **three optical instances of two existing performances**. It does not add a new physical performance, run simulation, establish coupled three-person dynamics, train a model, or change the current fixed cameras. The moving-camera experiments remain accepted separate evidence.

## Frozen material targets

The exact material addresses and all required camera states are in `design.json`.

| Target | Material address |
| --- | --- |
| Right lower leg | `dancer_003.right_knee_to_right_ankle.body`, local triangle 17, vertices `[16,19,18]` |
| Upper torso | `dancer_003.thoracic_to_chest.body`, local triangle 11, vertices `[10,13,12]` |

Their sample IDs are:

```text
surface_3d9416780aec8180491fe9c5c30d9b27bb17481f6b39c0bc99c802c8ca162bf9
surface_a3fdaf3a2c3b9f88443379cd5a84c04c44c5f9dd4bd50276f897420b61fb8ddf
```

The upper-torso sample has same-part self-obstruction in the opposite western view: SW at 701/749, then NW at 797. The package checks that distinction directly. It does not substitute another target if the native evidence disagrees.

## Outputs and preservation

| Purpose | Location |
| --- | --- |
| Plan, native meshes, measured evidence, catalog, reports, and logs | `data/attribution_step64/` |
| New source and native readback reports | `data/physics_step64*.json` |
| New native scene | `scenes/physics_step64_inspection.blend` |
| Capture annotations and verification | `data/capture_step64_smoke/` |
| Original native RGB and capture preview | `renders/capture_step64_smoke/` |
| Combined attribution review | `renders/attribution_step64/index.html` |

The current instance compiler, native inspector, capture pipeline, and Step 54/59 measurement helpers are hash-bound and reused. This package adds its own orchestration and review files. It replaces no historical runtime source and preserves accepted recordings, scenes, captures, and Step 63 outputs. The new `.blend` stays on your machine; its hash and native readback evidence are included in the return.

## What has already been checked

Before delivery, the new placement was compiled from the actual accepted recordings. The shared geometry audit passed over all 1,401 timestamps: minimum conservative actor-box separation was about **0.7037 m**, and fixed-camera margins ranged from about **0.2733 to 0.3381**.

Offline preplanning used the accepted Step 59 evaluated meshes, a translated copy of actor 1, and the unchanged material-exposure implementation. It found and froze the two targets above. **Fresh native Step 64 scene extraction, capture, and verification remain the work of your local run.** The download does not contain a claimed successful native Step 64 result.

The archived `evidence/preplan/preplan.py` records that earlier workspace-specific planning recipe. It requires the recovered historical artifacts and paths from that analysis workspace; it is **not a user run command or a Step 64 dependency**. Use `run.py` as shown above. Step 63's included return-review materials are historical evidence of its closure.

Material exposure remains a sparse geometric measurement. A joint ray first hitting its own actor does not establish joint visibility; the surface-sample counts are not visible-body-area percentages. Rechecking rays in a separate Python process uses the same inherited intersection algorithm, not an independent algorithm. Three sampled times do not establish continuous transition times. No learned detection, identity association, tracking, camera estimation, fusion, or hidden-pose reconstruction is claimed.
