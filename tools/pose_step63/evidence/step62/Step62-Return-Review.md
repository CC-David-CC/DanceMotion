# DanceMotion — Step 62 return-evidence review

**Decision: Step 62's four-state capture is supported by the returned evidence and can be closed.** The implementation and the user's visual approval were already complete. This review supplies additional checks of the returned bytes and recovered earlier artifacts. It does not require another capture or visual-approval gate.

## What was actually checked here

The current archive `framing_step62_return(1).zip` was safely extracted without modifying it. Earlier Step 59 and Step 52 sequence archives were recovered to supply their exact referenced meshes, records, and fixed-camera images.

- All **27 non-manifest files** in the Step 62 return match its SHA-256 manifest, whose inventory exactly covers the archive payload.
- **79 recovered prior files** match the hashes in the Step 62 manifest. These include the copied mesh/evidence records and the earlier sequence annotations and 16 reused PNGs.
- All **20 relevant PNGs** fully decode at 1280 × 720 RGB: four new captures and 16 reused fixed-camera images. The 16 fixed images keep their original paths, bytes, observation bindings, projected labels, and surface-evidence records.
- All **1,280 joint projections** across the 20 images recompute from the returned native camera matrices and complete world targets. The largest difference from stored projected labels is **9.094947017729282e-13 px**.
- The **256 new-camera projections** agree with the recorded Blender projection witness. The maximum Euclidean discrepancy is **0.000278737194927057 px**, reproducing the native report and remaining below the unchanged **0.002 px** limit.
- Each timestamp retains both identities and all **64 joint targets**. The complete recorded state, recording-instance provenance, render settings, and native scene fingerprints match the earlier accepted Step 52 sequence. **98 off-image new-camera joint labels** remain present with their original finite, unbounded coordinates.
- Four copied native meshes reproduce the complete reported triangle/frustum classifications **exactly**, using the hash-identified Step 62 clipping implementation. This is reproduction of that algorithm, not an independent clipping algorithm or a fresh native extraction.
- A separately written NumPy triangle-intersection calculation checks the nearest hit for **158 in-domain joint segments and 2,025 in-domain surface segments**. The maximum distance discrepancy is **1.4832579608992091e-13 m**, within the unchanged **1e-7 m** surface endpoint tolerance. All **3,312 material-sample projections** independently recompute from their frozen triangle addresses, including the **1,287 outside-domain cases**.
- The actual returned JavaScript coverage API was executed against independently computed contributor sets for **128 camera subsets** and **1,304 ordered selections**, including the empty selection at each timestamp. This covers **1,079,712 material-sample attributions**. Input evidence was not mutated. No browser interaction or asynchronous image-loading test was run.

The general returned-record audit contains **183 passing check groups**, with zero failures. The geometry and JavaScript audits also pass.

## Observed four-state result

| Original frame | Exact recorded time (s) | Measured new-camera relation | New-camera joints outside image | New-camera exposed material samples | Exposed samples in the union of five cameras |
|---|---:|---|---:|---:|---:|
| 701 | 7.000000000000672 | Full | 0 / 64 | 90 | 192 |
| 737 | 7.360000000000793 | Partial | 34 / 64 | 40 | 192 |
| 749 | 7.480000000000833 | Outside | 64 / 64 | 0 | 188 |
| 797 | 7.960000000000993 | Full | 0 / 64 | 91 | 193 |

At frame 737, the nearer dancer is partially cut off and the farther dancer is outside the view. At frame 749, **zero triangles from either dancer intersect the camera frustum**, but the camera delivers an ordinary, valid PNG and retains its current observation. All 828 material samples are outside that camera's domain; the four fixed views still supply exposure evidence for 188 distinct samples. Selecting no cameras yields zero current exposure support while complete simulator truth remains available.

These sample counts are neither body-area percentages nor anatomical visibility measurements. The returned data preserve 52 `boundary_unresolved` surface cases across the four new views; the review does not convert them to exposed or hidden results.

The looking-away PNG still contains shadows. “No dancer body in the camera frustum” is therefore the supported geometric statement; “no visual information about the dancers” would be incorrect.

## Limits preserved

This is a **four-state smoke capture**, not a completed continuous panning sequence. The review ran no Blender render, physics simulation, fresh mesh extraction, native `.blend` validation, learned camera estimation, tracking, hidden-pose completion, or fusion.

The ray cross-check separately verifies nearest-hit geometry on the supplied meshes. It does not claim to validate every inherited numerical-boundary classification rule independently. The frustum check reuses the accepted clipping algorithm. Hash agreement establishes consistency of supplied artifacts; it does not establish an independent historical native scene.

The native capture references `scenes/physics_step52_inspection.blend` with SHA-256 `c82771d3d2c4f6ed8ff0a83538565e98c0fb6aafdbf198f762d15b99f08e0768`. Those native bytes were not supplied to this review and were not revalidated. Earlier accepted review and native execution remain distinct from the checks performed here. The remaining historical files listed by the manifest are not all needed to check this four-state return and were not exhaustively reconstructed.

One inherited descriptive string in `data/framing_step62/supervision.json` still says “Surface queries not measured.” Its per-view fields and exact evidence references correctly identify measured first-surface records. This is stale summary wording, not missing measurements; the accepted file was left untouched. Subsequent generated metadata should use accurate wording.

## Relevant earlier ten-person evidence

The recovered `step52_ten_smoke_return.zip` contains an earlier actual native ten-person smoke capture. Its reports describe **10 persistent scene identities**, **12 PNGs**, four fixed cameras at frames 401, 751, and 1101, **960 unique 3D joint positions**, and **3,840 image projection checks**, with reported maximum native error **0.00012298593159834444 px**.

The ten instances reuse **two recorded performances**, `whole_left_1000hz` and `whole_right_1000hz`, at ten declared positions. The source clip contains 1,401 samples over 14 seconds and 14,010 person states. This establishes ten-instance capture support; it does not establish ten separately learned performers, coupled interpersonal dynamics, arbitrary choreography, or a completed ten-person rendered sequence. These ten-person counts were read and cross-inspected in the recovered reports; the ten-person native run was not rerun in this review.

## Reproducible audit artifacts

- `audit_step62.py` → `return_audit.json`: payload hashes, PNG decoding, numerical projections, truth retention, provenance, and record consistency. Requires Python and Pillow.
- `audit_geometry.py` → `geometry_audit.json`: copied mesh/domain reproduction, independent material projection and nearest-hit checks, exact fixed-view evidence reuse. Requires Python, NumPy, the recovered Step 59 files, and the original Step 62 source package.
- `audit_viewer.cjs` → `viewer_audit.json`: actual returned JavaScript coverage API. Requires Node.js.

The result JSONs state exactly which checks were executed and preserve their qualifications. No accepted project file was modified.
