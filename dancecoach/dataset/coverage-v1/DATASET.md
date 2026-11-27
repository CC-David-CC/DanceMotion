# DanceCoach synthetic capture dataset

Use [release.json](release.json) for verified single-person captures and the separate two-person scene index. Each row points to a local training pack and the llm-60 directory containing its original 384×288 PNGs, calibrated camera manifests and native Blender scenes. [shards.json](shards.json) is the production queue. A queue entry becomes a dataset entry after its rendered images, timebase, geometry, camera matrices, first-surface labels and physics admission have passed verification.

A generated forward left-leg lift on the right support foot passed the strict 1 cm gate with motor feedback on all three adult rigs. Keep this guide family in development. At 50 Hz, every exposure interval spans 40 native 0.5 ms physics steps. A matched 3 ms replay lost the large rig's tracking qualification. [Motor trials](balance-pilot/direction-transfer-261140086/weight-shift/forward-reinstalled/dip-prompt-9f533494f4bf7538a704/physics/qualified-corrected.json) · [Conservation and timestep refinement](balance-pilot/direction-transfer-261140086/weight-shift/forward-reinstalled/dip-prompt-9f533494f4bf7538a704/physics/qualified-corrected-conservation.json) · [3 ms comparison](balance-pilot/direction-transfer-261140086/weight-shift/forward-reinstalled/dip-prompt-9f533494f4bf7538a704/physics/qualified-corrected-3ms-study.json)

The forward-lift capture adds 24,048 verified images from two rooms, three rigs and eight cameras per rig. All images share one source motion and one development group. Full resolution images, native .blend scenes and camera labels are on llm-49 and llm-60. [Capture inventory](balance-pilot/direction-transfer-261140086/weight-shift/forward-reinstalled/dip-prompt-9f533494f4bf7538a704/development-captures/inventory.json) · [Image archive checks](balance-pilot/direction-transfer-261140086/weight-shift/forward-reinstalled/dip-prompt-9f533494f4bf7538a704/development-captures/llm-49-archive-check.json)

The guided one-leg DiP trials are development examples. A tested left-balance take exceeded the 1 cm landmark limit on all three rigs. Its generated motions, controller failures and replay remain available for comparison. [Generator experiments](balance-pilot/dip-full-body-comparison.json) · [Physical trials](balance-pilot/dip-prompt-e638a1dadde843954a19/physics/contact-guide-comparison.json)

Four subsequent DiP proposals completed free-root single support and recovery on three rigs each. All 12 retain generated targets, control plans, native joint poses and shoe loads. All exceeded the original-source error threshold, so these 12 executions contribute zero additional rendered training examples. [Development matrix](balance-pilot/dip-prompt-65ec9eae8188a3542f56/physics/donor-effort-all-sources.json) · [Two-body replay](balance-pilot/dip-prompt-65ec9eae8188a3542f56/physics/same-generated-balance.mp4)

### Left-foot balance development supplement

Two guided DiP source motions qualified on three adult-size MuJoCo rigs at 0.5 ms. Twelve native Blender scenes contain 48,096 images (2 motions × 3 rigs × 2 rooms × 8 cameras × 501 exposures). Each scene preserves full-resolution PNGs, camera matrices and first-surface labels on llm-60. Each local take contains its compact RGB/label pack, clock-aligned physical loads and work, visible shoe heights and first-hit skin weights. The linked replay covers every rig, room and camera. These takes share one source-guide family used for fitting and belong together in development. The earlier 263,816-image release is tabulated below. [Looping replays](balance-pilot/dip-prompt-5a0bacb06e4816259c10/development-captures/index.html) · [Inventory and file locations](balance-pilot/dip-prompt-5a0bacb06e4816259c10/development-captures/inventory.json) · [View coverage](balance-pilot/dip-prompt-5a0bacb06e4816259c10/development-captures/review.json) · [Fine physics runs](balance-pilot/dip-prompt-5a0bacb06e4816259c10/physics/qualified-1ms-500us.json) · [Failed 3 ms repeats](balance-pilot/dip-prompt-5a0bacb06e4816259c10/physics/qualified-1ms-500us-3ms-study.json)

Use `Sequences(".", "development", seed=42, collection="dip-balance")` from the dataset directory. Each window returns calibrated RGB inputs and matched joint, first-surface, ankle/toe skin-weight and 20 ms physics targets. Choose 1, 2, 4 or 8 cameras with `window(nviews=...)`. Compact images are available locally. Full-resolution PNGs are on llm-60 under the recorded capture directory. [Compact reader verification](balance-pilot/dip-prompt-5a0bacb06e4816259c10/development-captures/reader-check.json) · [Native-resolution reader verification](balance-pilot/dip-prompt-5a0bacb06e4816259c10/development-captures/full-reader-check.json)

### Right-foot balance development supplement

Take 261140081-1 on the baseline rig reproduced the generated right-foot balance with a 5.35 mm worst joint error over 20,001 native states. The 10-second capture has 8,016 images across two rooms, three fixed cameras, five moving cameras and 501 synchronized exposures. It contains one guided performance. All seven qualified simulations in the underlying comparison reproduced their saved poses and shoe loads on independent replay. The largest running work-versus-energy difference was 0.356 J. [Native trial matrix](balance-pilot/dip-prompt-cd233e7b2122103aa835/physics/family-261140081-1-repeat0.15-tilt13.5-shared-shoes-installed.json) · [Physics budgets](balance-pilot/dip-prompt-cd233e7b2122103aa835/physics/family-261140081-1-repeat0.15-tilt13.5-shared-shoes-installed-budgets.json)

Select this performance with `window(nviews=2, skill="right-foot balance")` in the development `dip-balance` collection. On sampled windows with 1, 2, 4 and 8 views, the largest native-resolution reprojection residual was 0.000027 pixels. During the hold the fixed front and side cameras in the rehearsal room saw the corresponding shoe skin at 304 of 608 ankle/toe landmark-times. All eight cameras covered 608. [Linked camera replay](balance-pilot/dip-prompt-cd233e7b2122103aa835/development-captures/index.html) · [Full-resolution window checks](balance-pilot/dip-prompt-cd233e7b2122103aa835/development-captures/full-reader-check.json)

### Two dancers balancing on opposite feet

The large rig performs right-foot take 261140081-0 and the small rig performs left-foot take 261140052-1. The two independent MuJoCo executions are translated into disjoint positions in the same Blender room. Both complete ten-second performances retain their own identities, targets and measured shoe loads. There are 8,016 clean images across two rooms and eight synchronized cameras. Camera-center heights span 0.36–2.85 m and horizontal fields of view span 36.06–76.26°. [Composition, camera ranges and first-surface counts](balance-pilot/dip-groups/opposite-balances/group-check.json)

During the shared hold, a ray to the first dancer’s lifted ankle hit the other dancer first in the rear-diagonal studio camera at all 152 exposures. The fixed front camera hit the intended dancer first at all 152. Use `Sequences(".", "development", seed=42, people=2, collection="dip-balance")` for synchronized RGB, both world trajectories, per-person first-surface ownership and the preceding 20 ms force/work intervals. The force arrays use the subject order recorded in each window. [Two-view replay with shoe loads](balance-pilot/dip-groups/opposite-balances/opposite-balances.mp4) · [Native-resolution reader verification](balance-pilot/dip-groups/opposite-balances/full-reader-check.json)

### Right-foot balance across body sizes

The three-body feedback batch has three passing generated takes on all three nominal adult rigs, giving 72,144 images in 18 scenes. All four generator proposals and twelve motor trials were retained. The fourth proposal exceeded the joint-error limit on every rig. The three passing takes share one physical guide family. Across pairs of takes on a given rig the largest realized joint displacement between corresponding camera frames was 1.83 mm. Use this batch for camera, body-size and simulation checks. Independent movement examples are still needed for an accuracy claim about other performances. [Three-size replay](https://arpa.net.ai/dancecoach/6/right-foot-rigs/) · [Inventory](balance-pilot/dip-prompt-1c98da591c65f54267c9/capture-reports/inventory.json) · [Within-family differences](balance-pilot/dip-prompt-1c98da591c65f54267c9/physics/within-family-diversity.json)

The 16 fresh forward and sideways source motions passed the foot-path screens. The 48 powered trials yielded zero qualified examples. Keep these sources and available rig traces in the development records. [Decisions](balance-pilot/direction-transfer-261140086/foot-paths/joint-results.json) · [Comparison of generated, planned and realized paths](balance-pilot/direction-transfer-261140086/foot-paths/selected-tracking.json)

For new DiP balance banks, run `dip_physics.py BANK --check-start --rig-comparison MATRIX` from the balance pilot environment. Supply the path to a qualified three-rig native comparison. This fits the loaded standing pose inside the compiled angular limits and checks ten seconds of native support, joint limits, contact, motor capacity and tracking before executing the moving plan. The run writes `physics-checked-start/verification.json` alongside the original trials. The checked entry point qualified the starting poses for forward take 5 and sideways take 3 on all three rigs. All six moving performances exceeded the native tracking limit. [Forward take](balance-pilot/direction-transfer-261140086/foot-paths/forward/dip-prompt-3c1599681a2ba7a1b57d/physics-checked-start/verification.json) · [Sideways take](balance-pilot/direction-transfer-261140086/foot-paths/outward/dip-prompt-06445d548fe08bc0c28e/physics-checked-start/verification.json)

A matched weight-shift cue produced 16 screened directional clips, and small-rig physics feedback produced eight further forward clips from the same family. These are saved development targets. The baseline sideways replay compares two controllers on one source. Each compared execution missed the native joint gate. [Saved motions and protocol](balance-pilot/direction-transfer-261140086/weight-shift/protocol.json) · [Controller replay](https://arpa.net.ai/dancecoach/6/sideways-shoe-roll.mp4)

The full reader, calibrated images, all 18 movies and per-exposure labels are on `llm-60` under `~/Projects/DanceMotion/dancecoach/dataset/coverage-v1/balance-pilot/dip-prompt-1c98da591c65f54267c9/development-captures/`. The local `capture-reports/` directory holds the verified catalog and review records. Checks on every rig/take combination with 1, 2, 4 and 8 views reproduced projected joint coordinates with at most 0.000027 pixels discrepancy at native resolution. [Native reader evidence](balance-pilot/dip-prompt-1c98da591c65f54267c9/capture-reports/full-reader-check.json) · [Compact reader evidence](balance-pilot/dip-prompt-1c98da591c65f54267c9/capture-reports/reader-check.json)

## Verified release

| Partition | Independent source motions | Single-person images | Two-person images | All images |
|---|---:|---:|---:|---:|
| Training | 14 | 113,624 | 5,776 | 119,400 |
| Development | 6 | 80,544 | 2,248 | 82,792 |
| Reserved test | 5 | 60,336 | 1,288 | 61,624 |
| Total | 25 | 254,504 | 9,312 | 263,816 |

The four paired performances reuse source motions within their own partitions. The native-image audit found zero identical PNG hashes across partitions. Across 85 single-person packs, the maximum error of any scored joint against its prepared MuJoCo target was 8.82 mm. The multi-person scenes contain 28,628 cross-person first hits after excluding duplicate shoulder slots. [Image audit](image-overlap.json) · [View coverage](view-coverage.json) · [Detector weights and sample inference](development-baseline/README.md).

A supplementary guided DART development fixture contains one two-wave performance with 4,088 native images across two rooms. Its training pack has 20 measured joints, a guide-based split identifier and 511 synchronized 50 Hz timestamps. The table above covers the earlier release. [DART capture inventory](balance-pilot/dart-typed-leg-63/capture-baseline/inventory.json) · [Four-camera replay](balance-pilot/dart-typed-leg-63/capture-baseline/camera-replay.mp4)

The eight-camera DART supplement contains **130,816 native images** from eight generated sources, six guide families, fourteen physical executions and sixteen camera-layout captures. Each capture spans 511 instants in two rooms. Three cameras are stationary and five translate or pan. The PNGs and Blender scenes are on llm-60 at the full paths in each inventory. The compact local packs retain every exposure at 64 × 48, its calibration, realised world joints and projected coordinates. Per-room files hold first-surface labels. [Five-action inventory](balance-pilot/dart-basic-evidence.json) · [Camera subset coverage](balance-pilot/dart-view-coverage.json) · [Paired camera-layout comparison](balance-pilot/dart-camera-pairs.json)

From this folder, use `Sequences(".", "development", seed=42, collection="dart")` and call `window(length=32, nviews=2)` for synchronized RGB. Set the view count to 1, 4 or 8 for the other configurations. The collection is available for development inspection. It includes controller tuning takes and shared generation guides. Run `check_reader.py --collection dart` to verify exposure time, joint projections and image/label alignment. [Reader checks](balance-pilot/dart-reader-check.json) · [Left overhead raise](balance-pilot/dart-basic-65-sweep-left/capture-eight-mri-baseline/camera-replay.mp4) · [Right overhead raise](balance-pilot/dart-basic-65-sweep-right/capture-eight-mri-baseline/camera-replay.mp4)

A seventeenth capture uses the large rig's 0.5 ms physics replay of the same left raise. Its 8,176 additional images bring the eight-camera supplement to **138,992 images**. The original guide group also contains the refined take. A 0.25 ms cross-check preserved positive loads on both shoes. At corresponding camera timestamps the largest joint difference between the two refined trajectories was 0.495 mm. The native force traces retain higher timestep sensitivity. [Refined capture](balance-pilot/dart-basic-65-sweep-left/refined-captures/capture-eight-500us-mri-large/inventory.json) · [Four-view video](balance-pilot/dart-basic-65-sweep-left/refined-captures/capture-eight-500us-mri-large/camera-replay.mp4) · [Conservation and convergence](balance-pilot/dart-basic-65-sweep-left/double-support-whole-body-arm-detail-smooth1-arm-start0.65-native-pressure/raise-left/mri-large/impulse-check/convergence.json)

### Rig-fitted Blender captures

For the five basic actions, use `Sequences(".", "development", seed=42, collection="dart-refined")`. This collection selects the fitted head, wrist-driven hands and articulated foot meshes on the 0.5 ms physics trajectories. The older images above retain the original mesh registration for comparisons. The five selected DART source performances produced 15 physical executions and 30 Blender scenes. Each scene has 511 clean exposures per camera at 50 Hz from three fixed and five moving cameras. Keep all rig sizes, rooms and views of a source together when assigning a split. This collection contains controller-development performances. [Offline replays and measurements](balance-pilot/dart-rig-skin-replays/index.html) · [Source and capture matrix](balance-pilot/dart-rig-skin-captures.json)

Use `window(length=32, nviews=2)` to read the local 64×48 images, or set `full_resolution=True` on llm-60 for the native 384×288 PNGs. Each capture inventory records the native directory and pack hash. Its `native-files.sha256` lists the original images, scene files, physical trajectories, geometry, calibration and label archives. Run `sha256sum -c native-files.sha256` from that native directory to verify the archived files. [Storage inventories](balance-pilot/dart-rig-skin-storage.json) · [Compact reader check](balance-pilot/dart-rig-skin-reader.json) · [Native reader check](balance-pilot/dart-rig-skin-native-reader.json)

Targets include `preceding_physics_interval` with shoe forces, impulses and work over the 40 native steps leading to each exposure. The first exposure has no preceding interval. The `source_wrist_surface` target identifies the first intersected triangle and its interpolated skinning weights. At a given wrist and time, a camera counts toward the table when a ray to the joint first intersects a triangle with at least 50% combined interpolated weight from that side’s forearm and hand. Counts include both wrists in each room. [Native physics intervals](balance-pilot/dart-refined-camera-loads.json) · [Independent triangle reconstruction](balance-pilot/dart-rig-skin-wrist-check.json) · [Per-motion camera coverage](balance-pilot/dart-rig-skin-replays/wrist-coverage.json)

| Camera subset | Wrist timestamps covered by at least one camera | Covered by at least two |
|---|---:|---:|
| Front | 29,228 / 30,660 | 0 |
| Front and side | 30,570 / 30,660 | 18,486 / 30,660 |
| Four cameras | 30,660 / 30,660 | 30,415 / 30,660 |
| Eight cameras | 30,660 / 30,660 | 30,660 / 30,660 |

## What a sample means

The DART two-dancer supplement adds 16,352 images across two layouts and two rooms. It pairs a right-hand wave and a left-hand overhead raise from separate guide families, rendered as two equal-colored figures. Each has a stable ID and 20 labeled world landmarks. In each layout there are 511 simultaneous exposures per camera and room, with both source motions played in full. Both layouts share the same motions and calibrations. The simulation qualified each actor independently and checked that their skin envelopes stay separated in the combined scene. Select `collection="dart", people=2, split="development"` in the sequence reader to obtain paired tensors or single views of the same performance. [Source and occlusion comparison](balance-pilot/dart-groups/comparison.json) · [Watch the wrist across two views](balance-pilot/dart-groups/active-wrist-obstruction/wrist-evidence.mp4)

One performance is one generated motion trajectory. A physical trial applies a specified body and mass profile to a performance. A scene places a trial in a room. A synchronized observation consists of all cameras at a simulation time. The original prompt, checkpoint hash, seed, generation frequency and raw motion are in each trial directory. The reference edit, motor-run trajectory, compiled physical rig and measured tracking error are retained. The target for image recovery is the **realized world-space trajectory** in metres. A prepared arm phrase can differ substantially from its original generated trajectory.

| Data | Location and convention |
|---|---|
| Clean images | Native PNGs at 384×288; lossless NPZ packs contain 64×48 RGB derivatives. Axes are room, tick, camera, image row, image column, channel. |
| Time | Synchronized 50 Hz. One time coordinate per physical pose. |
| World joints | Z-up, in metres. The single-person array is tick × landmark × XYZ. Slots 13 and 14 coincide with shoulders 16 and 17. Score 20 distinct landmarks. |
| Calibration | Each exposure has intrinsics and world-to-camera extrinsics. Camera axes are right, down and forward. Pixel coordinates are relative to the raster edges. Use K for native images and K_rgb for packed images. |
| Framing | in_frame and within_clip are separate. Both must hold for a valid camera-domain observation. |
| First surface | Per-joint geometric ray labels. Class 0 is outside the camera domain, 1 is a clear segment to the joint, 2 hits the same dancer, 3 hits another dancer, 4 hits the environment, 5 is unregistered. A same-dancer hit can be a different body part in front of the joint. |
| Individual body | Read rig-report.json and actuated_model.xml for size, segment masses and motor limits. The masses stay fixed during each trial. |
| Multiple dancers | Under groups/, each checked pair has stable subject IDs, its constituent motion groups, world offsets, time intervals and a group-check.json. Group packs include a person axis on joint targets. Pair members come from a common source split. Pairs combine spatially separated independent physical trials. |

The two-room capture uses a plain studio and a rehearsal room with a wall and barre. The mixed rig combines two wall cameras and two moving cameras. Height, focal length, target offset and distance vary across seeds. The original rig is retained as a repeated camera control across the actions. Within a mixed shard, material and lighting draws stay fixed through the clip. Read room/camera-paths.json for these parameters. Seeded synthetic views do not establish population or real-phone coverage.

## Synthetic knee geometry and floor loads

The [label index](support-labels/index.json) joins each training camera pack and dancer ID to a physical trace by SHA-256 and source tick interval, inclusive. Select the actor's start tick plus the capture tick within that interval. Each trace stores the 50 Hz time in seconds, unsigned left/right knee bend in degrees (zero for a straight hip–knee–ankle chain) and mean floor normal force in newtons for the left sole, right sole and all other floor contacts. Each force row averages the native MuJoCo steps between the preceding and current exposure. At tick zero all three force values are missing. The original 1 ms forces are in the linked trajectory under `load_N`. Camera motion and view occlusion do not change this simulated force. Real footage alone cannot supply its value in newtons.

Rebuild with `label_support.py`. The [independent check](support-labels/verification.json) covers 10,181 physical pose ticks. The 119,400 training images represent 14 source motions, including one knee-bend source. Every view of a tick refers to the same physical labels.

### Lower-body supplements

The [second shallow bend](knee-dip-trials/261133034/capture-verification.json) adds one related source on three rigs and 15,624 verified single-person images. A [paired scene](supplement-groups/staggered-bends/group-check.json) combines the smaller rig from that source with the larger rig from the original bend. Both use training sources. All four cameras record every scene tick in each of two rooms. These additions are indexed separately from the frozen release totals above.

The paired scene uses source ticks 0–590 for dancer_001 and 60–650 for dancer_002. The clock starts at zero in both rooms. The simulated bodies were run independently and their skin envelopes are spatially disjoint. Their shared appearance, identities, camera rays and mutual obstruction are rendered together. The [event check](supplement-groups/staggered-bends/bend-check.json) records each dancer’s deepest bilateral knee bend in scene time and original source time. Its adjacent `paired-support.npz` contains source tick, knee angles (left, right) and mean floor-normal loads (left, right, other) per scene tick and dancer. At scene tick zero dancer_002 already has a preceding physical load interval in its source.

Native PNGs and Blender scenes are under `llm-60:dancecoach-planted-capture/dancecoach/dataset/coverage-v1/supplement-groups/staggered-bends/`. Rebuild the composition using `compose_group.py` with layout seed 812 and `--second-start-tick 60`, the small 261133034 source first and large 261130011 source second. Run `pack_group.py` with the group folder followed by `lower-body.json` and `knee-dip-capture.json`. Run `label_group_bends.py` on the packed folder to verify the angle and force joins. [Two-view replay](supplement-groups/staggered-bends/two-views.mp4)

### Blinded knee-timing review

Three controlled timing variations of the same pair add 13,680 native images in two rooms with four cameras. The two source groups retain their training assignment. The reviewer gets 11.4 seconds per variation, using two synchronized studio views at 50 Hz. The [review packet](bend-review/review-packet.zip) includes the videos, instructions and a blank response sheet. Keep the evaluator files outside the reviewer handoff.

The reviewer marks who reached the bottom first, a plausible time range for each dancer and which views were judgeable. The rubric defines “together” as within 0.20 s. This is a synthetic measurement exercise. Its timing tolerance is a choice for this review. For a returned sheet use `python3 bend-review/score.py PATH_TO_CSV`. The score retains uncertainty, interval width, signed midpoint error and the reviewer’s view judgments. [Mechanical verification](bend-review/verification.json) checks all frames of each distributed video against the corresponding capture and exercises scoring with artificial responses. Independent human responses are pending.

### T2M-GPT arm raises

The [supplement](t2m-raises/verification.json) adds two text-conditioned performances, six MuJoCo trials and 7,728 verified Blender images. Each seed retains its raw generator output, checkpoint hashes, rig-specific planted plan, realized joints and label checks. The supplementary `physical-labels.npz` beside each packed capture includes the height of the requested wrist relative to its own shoulder in metres. Camera changes reuse the same world-space measurements. Both sources belong to training. This supplement keeps the original v1 totals reproducible. [Left raise](shards/t2m-raise-left-261137000-baseline/two-views.mp4) · [Right raise](shards/t2m-raise-right-261137032-baseline/two-views.mp4).

## Training and evaluation

The split unit is the underlying performance. Keep every body variant, camera, room, frame and derived clip with its source. The previous six held-out performances have been inspected; they are development data in this release. The new test partition reserves an additional qualifying source per basic action. The release includes a phase-normalized wrist-path comparison between distinct source groups across splits. Short distances flag similar choreography even if the files have different hashes. Report performance by action, body, framing, camera subset and source clip alongside the aggregate. Static stands contribute many near-identical poses.

The sequence reader draws a skill, then a performance, then a physical trial. It supports synchronized camera subsets. For eight views, select the eight-view rig with `minimum_views=8`. Use `people=2` for pairs. From this directory:

```python
from sequence import Sequences

reader = Sequences(".", "train", seed=42)
inputs, targets, take = reader.window(32, nviews=2, transport=True, sensor=True)
```

With training perturbations enabled, each transmitted exposure has 0–4 ticks of delay and a 2% independent chance of loss. A receiver gets the newest arrived exposure at its own tick. Reused images retain their exposure's calibration and sensor realization. A window with no delivered image yet marks it unavailable. Per-view blur, quantization, compression and noise are simple 8-bit image proxies. Clean archives are retained. Development and test readers reject perturbations. Use full_resolution=True on the native capture host for the original PNGs.

## Current coverage limits

The basic curriculum covers planted stand, unilateral raises, opening both arms and waving twice. Three adult-derived body configurations and one skinned character family do not represent the full variation in anatomy, clothing, age or ballet shoes. Two-person obstruction and limited room geometry are available. Traveling dance, turns, aerial skills, a crowded class, unknown real camera calibration and professional technique scoring need their own qualified samples and independent tests. Reserve the additional lower-body proposals as research inputs. The one admitted shallow knee bend is training-only. In a fresh 96-proposal run, eight met the bend screen and zero also stayed in place. [Transfer screen](lower-body-trials/transfer-source-screen.json).

## Controlled comparisons

| Question | Samples |
|---|---|
| What changes with body proportions? | The main [capture matrix](shards.json) repeats 15 performances on all three builds with camera and appearance seed fixed within a performance. |
| Can appearance alone reveal the action? | [Matched scenes](controls.json) use a common camera, clothing and lighting draw across the five actions within each split. Split-specific draws allow transfer testing. |
| What changes with view count? | [Eight-view captures](eight-view.json) repeat a right-arm raise on an eight-camera rig for each split. Subset the same synchronized take to compare eight, four, two and one view. |
| How much independent motion is there? | Count source hashes per split. [Additional training performances](additional-training.json) introduce distinct trajectories. Body and camera variants of a source share a split. |
| What happens when dancers obstruct each other? | Use the group packs and first-surface owners. Time intervals in the scene metadata identify when a source performance was shortened to match its partner. [Four synchronized views of the paired raises](groups/train-raises/four-views.mp4) · [Annotated still](groups/train-raises/occlusion-qa.jpg). |

The released basic phrases come from MotionGPT. The knee trajectory follows a planted bilateral plan derived from the source flexion. Inspect `physics.generated_peak_cm` alongside `physics.peak_cm` in each motion-check.json to distinguish source edits from the controller's error following that plan. An admitted pose does not establish agreement with every detail of the generator prompt.

For paired packs, `target_world_m` has axes receiver tick, dancer, landmark, XYZ. `source_joints_px` has axes receiver tick, view, dancer, landmark, pixel XY. Check the exposure timestamp, availability, framing and clip flags before using a label. First-surface class and owner are supervision. The RGB observer receives only the input dictionary; keep targets, source identifiers, skill and file paths in the evaluator.

## Reproduce the audits

Run `release.py` to rebuild the index from completed captures, then `coverage_report.py` for joint-level camera coverage and `image_overlap.py` for exact PNG overlap across splits. The latter compares the SHA-256 of the native PNGs. Visually similar frames can have different hashes. `check_reader.py` exercises all released split, person-count and view-count combinations, independently reprojects the delivered exposure, and checks sensor-frame repetition. Its `--full-resolution` mode reads native PNGs on llm-60.

The development baseline uses a single-person RGB heatmap detector, 2,048 training image draws per distinct training trajectory, 1,200 optimizer updates and batch size 32. It scores 24 timestamps per performance in both rooms and all four views of the five matched-camera development takes. Evaluation uses isolated read-only RGB inputs; predicted pixels are hashed before the evaluator opens labels. Errors are in packed 64×48 pixel coordinates. This test measures 2D localization of in-frame joints, including obstructed joints. It does not measure identity tracking or 3D reconstruction.
