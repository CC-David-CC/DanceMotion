# DanceMotion continuation handoff — Step 62 return review

> **Repository note (2026-11-03):** This file records the user-provided handoff
> below. The return archive currently present in this checkout is
> `data/_framing_step62_return.zip`; the handoff refers to
> `data/framing_step62_return.zip`. The archive has not been reviewed here.

## Current status and immediate task

**Steps 60 and 61 are accepted**, including their native runs, returned-data reviews, and visual approval.

**Step 62 has run locally. The user has produced `data/framing_step62_return.zip` and explicitly approves the appearance of all four states.** That archive has **not yet been inspected in the conversation being compacted**.

**First action: review the attached Step 62 return package and reconcile its evidence with the intended contract below.** Preserve the user’s visual approval; another visual confirmation is unnecessary. If the returned evidence passes, close Step 62 as accepted.

Do not request a reinstall, rerender, or rebuild without identifying a concrete failure. Earlier downloadable links and extracted files may not exist in this new conversation. If verification requires unavailable dependencies, name the exact missing files and the checks they prevent. Do not claim those checks passed.

## Project and working environment

The project produces synthetic multi-person motion observations with complete simulator targets and truthful camera-specific evidence, supporting eventual perception, tracking, and multi-view learning. The broader goal includes 1–10 people, fixed cameras, and an independently movable additional camera. **The current accepted fixture contains two dancers.**

- Host: **`codiserver`**
- Project: **`/home/dflanag3/Projects/DanceMotion`**, also `~/Projects/DanceMotion`
- Blender: **5.0.1**
- Python: existing system Python; commands use `/usr/bin/python3` or `python3`
- Workflow: numbered implementation ZIP → pasteable Bash command → user runs locally → returns result ZIP/log and visual observation.

For this camera-experiment series, preserve the recorded motion, dancer placements, body geometry, room, lighting, four fixed cameras, accepted captures, and original `.blend`. Do not step physics, rebuild animation, install dependencies, or save over the source scene.

Use the existing capture, camera evaluation, projection, intersection, observation, temporal-reader, and supervisor interfaces. Retained evaluated meshes must match the scene fingerprints recorded during capture. Do not introduce a second renderer, collision proxy, or body representation.

**Unchanged numerical tolerances:**

| Check | Limit |
|---|---:|
| Body-geometry agreement | **1 µm** |
| Projection agreement | **0.002 pixels** |
| Surface-endpoint tolerance | **\(10^{-7}\) m** |

Follow the user’s design principle: fix the abstraction when an invariant fails; do not accumulate exceptions, duplicate pathways, or weaken tests to protect an earlier design.

## Shared temporal baseline

The accepted sequence uses **25 saved samples**, source frames **701, 705, …, 797**, with exact recorded timestamps approximately **7.00–7.96 seconds**.

Playback at **25 fps** presents one second of samples. The first-to-last recorded timestamp span is **0.96 seconds**. Stored timestamps are authoritative.

The existing **`camera_mobile_001`** experiment remains intact as a separate accepted viewpoint.

### Step 60 — accepted sparse cross-person occlusion

Stream: **`camera_occlusion_001`**.

Three captures at frames **701, 749, 797** establish exposed → obstructed by another dancer → exposed for **four persistent material samples** belonging to `dancer_002`. The obstruction is `dancer_001`.

These are locked material identities, not points selected anew at each timestamp. Recover exact identifiers from the accepted definitions; the descriptions below are not substitutes.

### Step 61 — accepted complete occlusion sequence

Step 61 completed the same path:

- **100 reused fixed-camera images**
- **3 accepted occlusion-camera images**
- **22 new occlusion-camera images**
- **125 total images, five streams, 25 timestamps**

The returned measurements established different obstruction intervals:

| Persistent sample on `dancer_002` | Samples blocked by `dancer_001` | First subsequent exposed sample | Designated complementary camera |
|---|---|---|---|
| Right lower leg | **749, 753** | **757**, approximately 7.56 s | `room_SE` |
| Chest-to-left-shoulder surface | **749, 753, 757** | **761**, approximately 7.60 s | `room_SW` |
| Pelvis surface | **733 through 761, stride 4** | **765**, approximately 7.64 s | `room_SW` |
| Lumbar-to-thoracic surface | **749, 753** | **757**, approximately 7.56 s | `room_SW` |

Each designated complementary camera exposes its corresponding sample at **all 25 captured timestamps**.

These are sampled surface-point classifications, not whole-body disappearance claims. Adjacent samples bracket changes; they do not establish exact transition times or rule out unsampled changes.

**Historical Step 61 review results:** 58/58 return hashes, 495/495 referenced prior files, 125/125 decoded PNGs, 1,408 new joint-ray records, 18,216 new surface-ray records, and 8,000 independently recomputed joint projections agreed. Maximum new native projection discrepancy was approximately **0.00006702 px**. Reader checks covered 775 camera subsets, 8,125 order permutations, 75 temporal ticks, and 45 JavaScript checks.

Those are prior review results, not checks performed in this new session. Ray recomputation used the inherited intersection implementation; it was not an independent ray algorithm. The prior review did not reopen Blender or independently verify unavailable source `.blend` bytes.

## Step 62 — partial framing and looking away

Original delivery: **`DanceMotion-Step62-Partial-Empty-Views.zip`**  
Installed tools: **`tools/framing_step62/`**  
Return archive: **`data/framing_step62_return.zip`**  
Review page: **`renders/framing_step62/index.html`**  
New capture output: **`data/capture_step62_smoke/`** and **`renders/capture_step62_smoke/`**

New stream: **`camera_framing_001`**.

The camera center stays at **`[4, -4, 2.2]` metres**. Its declared look direction pans away and returns using stationary intervals and smooth interpolation. Existing lens, sensor, resolution, and clipping settings are preserved. Read exact knots and settings from the bound request; do not reconstruct them from this summary.

| State | Source frame | Approximate time | Required geometry |
|---|---:|---:|---|
| Full framing | **701** | **7.00 s** | Both dancers fully inside the image |
| Partial framing | **737** | **7.36 s** | Nearer dancer partly cropped; farther dancer outside |
| Looking away | **749** | **7.48 s** | No dancer mesh intersects the camera frustum |
| Returned framing | **797** | **7.96 s** | Both dancers fully framed again |

Scope:

| Item | Count |
|---|---:|
| New RGB images | **4** |
| Reused fixed-camera images | **16** |
| Combined observations | **20**, across five streams |
| Shared captured timestamps | **4** |
| New joint queries | **256** |
| New material-surface queries | **3,312** |
| Camera-path samples checked | **25** |

Pre-render qualification against retained geometry passed the intended four states, with minimum sampled camera-center clearance **1.8 m**. That was a sampled geometric calculation, not native-render evidence or continuous swept-volume verification.

### Architectural correction already installed by Step 62

The capture previously conflated correct image/label production with requiring every dancer to fit completely inside the image.

Step 62 separates **measured framing** from **an experiment’s required full-body containment** through a versioned camera request. Original fixed cameras and historical requests retain their strict **3% framing margin**. Camera-pose, geometry, projection, scene-preservation, clearance, and integrity checks remain active.

The staged installer replaces exactly:

```text
tools/capture_step40/capture.py
tools/capture_step40/capture_core.py
tools/capture_step40/capture_cameras.py
```

Installation receipt:

```text
data/step62_framing_installation.json
```

Exact backups:

```text
data/source_backups/step62-camera-domain-...
```

Unknown edits or mixed installation states cause a stop. **Do not run earlier installers over this migration.** Existing tests, readers, intersection code, motion sources, and accepted outputs were not replaced.

### Required observation semantics

**A camera looking away supplies a valid current image. A missing camera supplies no image.** These conditions must remain distinct.

Each new image retains **all 64 joint labels and both complete person targets** in supervision. Off-image coordinates remain their actual projected values: no clamping, zero substitution, or deletion.

Outside-domain surface targets use the existing **`outside_camera_domain` / `outside_image`** classification, without fabricated obstruction hits.

The looking-away claim is checked by clipping **every evaluated actor triangle against all six camera-frustum planes**. Testing joint positions or triangle vertices alone is insufficient. Triangles crossing the frustum with all vertices outside must be detected; boundary contact cannot count as proof of an empty-body view.

“No direct actor triangle intersects the frustum” does not exclude shadows or indirect visual cues.

**Current boundary: actor geometry remains in the camera’s forward half-space.** Behind-camera and focal-plane targets still stop capture. Arbitrary 360-degree motion is not established.

The image-only interface receives no privileged calibration, identity, pose, or exposure fields.

### Evidence and viewer behavior

Across all these steps:

- Each camera keeps its own exposure/domain classification.
- Adding a complementary camera adds that camera’s attributed evidence; it never relabels an obstructed or out-of-frame view.
- No selected cameras means no image inputs and no exposure support.
- The complete simulator target persists and remains supervisor-only.

The Step 62 viewer has **four still states and no Play button**. Its projected-coordinate section retains off-image values. Overlay clipping is display-only.

All selected images must decode before a new timestamp’s panels and labels commit. Obsolete requests from rapid selections are discarded. Decode failure retains the previous complete sample.

## Prior delivery validation versus the pending native return review

Before delivery, Step 62 passed:

- **77** new Python contract tests
- **12** installation-safety tests
- **230** unchanged inherited tests
- **14** JavaScript checks
- **23** browser interaction checks
- **566/566** other checkpoint files preserved

Those tests used accepted geometry/fixed-camera images and explicitly constructed new-image/native-witness fixtures. The previous preparation environment had no Blender or `bpy`; the user’s local run supplies the native result now awaiting archive review.

Expected final workflow markers included:

```text
PARTIAL_EMPTY_VIEW_SMOKE_VERIFIED
STEP62_RETURN_PACKAGE_CREATED ...
```

Read the actual returned reports and logs; do not substitute expected markers for evidence.

## Return-review priorities

Inspect the archive manifest, reports, images, camera records, domain classifications, installation receipt, and available provenance. Verify hashes and measurement consistency wherever supplied dependencies permit.

Confirm that the looking-away state contains a real image, retains both world targets, and satisfies the direct-body frustum test. Check complete joint retention, unclamped coordinates, correct outside-domain records, and unchanged per-camera classifications when complementary views are selected.

Clearly distinguish supplied native records, executed recomputation, constructed tests, and unavailable checks. **The user’s visual inspection is already approved.**

## Proposed continuation after Step 62 review

The natural next bounded experiment is **Step 63: complete the same 25-sample framing trajectory**.

This is a proposal, **not an implemented or executed step**:

| Item | Proposed scope |
|---|---:|
| Reused fixed-camera images | **100** |
| Reused accepted framing-camera images | **4** |
| Missing framing-camera images to render | **21** |
| Completed catalog | **125 images, five streams, 25 timestamps** |
| New joint queries, with unchanged sampling | **1,344** |
| New surface queries, with unchanged sampling | **17,388** |

Preserve Step 62 as the sparse reference. Measure intermediate framing and exposure states independently; do not interpolate labels, force a tidy interval, alter the path, or claim exact between-sample transitions. Add synchronized playback and measured histories through the existing reader and image-decoding behavior.

**The immediate task remains reviewing the supplied Step 62 return and closing its acceptance accurately.**
