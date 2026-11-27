# Step65 feasibility: reuse the accepted ten-person scene

## Recommended scope

Reuse `data/physics_step52_ten.json` and its accepted native scene. Capture five exact original times from four fixed cameras and the unchanged Step60 moving-camera path: **25 new RGB images**. This is a sparse temporal observation experiment, with **no interpolation, retiming, new performances, scene rebuild, or interacting dynamics**.

The accepted source SHA256 is `be3266df5e4460f7af503a18b806c348f643d9d88fd43289d8237001ca62dfb0`. The current exact `recorded_motion.compile_instances` reproduces its complete loaded JSON structure, including all 14,010 person states, timestamps, recording references, and placements. Its request also exactly equals the accepted Step52 ten-instance example.

The retained ten-person native receipt is already `INSPECTION_SCENE_VERIFIED`, with all 1,401 source samples and 14,010 person states checked. Its existing RGB smoke captures are frames 401, 751, and 1101. Those images do not cover the newly selected times. New fixed-camera captures at the five selected times must therefore precede the moving-camera captures so that the current baseline-binding contract has exact matching source samples.

## Unchanged accepted instances

All entries use `data/mujoco_step50/report.json` and `data/phrase_step33.json`. The left and right trials are `whole_left_1000hz` and `whole_right_1000hz`.

| Instance | Recording | Constant XY translation, metres |
|---|---|---|
| dancer_001 | Left | (0, −1.2) |
| dancer_002 | Right | (0, +1.2) |
| dancer_003 | Left | (−2, −1.2) |
| dancer_004 | Right | (−2, +1.2) |
| dancer_005 | Left | (+2, −1.2) |
| dancer_006 | Right | (+2, +1.2) |
| dancer_007 | Left | (−4, −1.2) |
| dancer_008 | Right | (−4, +1.2) |
| dancer_009 | Left | (+4, −1.2) |
| dancer_010 | Right | (+4, +1.2) |

These are ten scene instances of two recorded performances. Scene IDs do not create independent performance diversity. This is the accepted ten-person source, not the Step64 special three-person obstruction placement. World/observation identities and labels must bind to this exact source; Step64 RGB and obstruction witness states must not be carried over to it.

## Full-source conservative geometry

The source geometry was reevaluated using the accepted FK, capsule bounds, and shoe surface evaluator at all 1,401 saved 100 Hz samples. Translation of these two canonical per-frame envelopes gives the ten immutable instance envelopes. All 45 actor-pair combinations were checked at every saved frame; their boxes remain disjoint with the existing required separation.

| Quantity | Measured bound |
|---|---:|
| Minimum axis separation of conservative actor boxes | 0.228057311 m |
| Frame of minimum separation | 651 |
| Minimum wall/ceiling clearance | 2.124000 m |
| Full-scene X envelope | −4.912404 to +4.912404 m |
| Full-scene Y envelope | −1.335920 to +1.568540 m |
| Full-scene Z envelope | −0.0005572 to +1.876000 m |

The four fixed-camera normalized margins over every saved actor envelope are NE 0.063468923, NW 0.063550094, SW 0.081787237, and SE 0.081584392. All exceed the existing 0.05 source gate. The replay already records a minimum rendered surface floor clearance of −0.5572 mm; this is an inherited measured outcome, not a new placement error or a floor repair. Its exact state is retained.

These bounds agree with the retained native inspection report's source-analysis values to floating-point accumulation precision. They certify sampled conservative separation and framing, not continuous collision-free trajectories between saved samples or inter-person physics.

## Sparse temporal selection

Use source frames **701, 725, 749, 773, 797**, corresponding nominally to **7.00, 7.24, 7.48, 7.72, 7.96 seconds**. Preserve the exact recorded floating-point timestamps rather than writing rounded nominal values into the source evidence.

The spacing is 24 saved samples, or 0.24 seconds. Set `presentation_fps: null` in `dancemotion.capture_work_request.v1`: 100/24 is not an integer presentation rate supported by the existing sequence schema. A timestamped scrubber or explicitly described held-frame display is appropriate. The five observations span 0.96 seconds; they are not a dense 100 Hz sequence or a newly generated continuous motion trace.

Expected work is 20 fixed RGBs followed by 5 moving-camera RGBs, 5 native mesh snapshots, 4,140 persistent primitive material points, and 103,500 per-view material-point queries. There are 1,600 distinct timestamped joint targets and 8,000 camera projections if all 32 canonical joints are retained for each of ten actors and five times.

## Recommended moving camera

Keep the existing Step60 camera path and inherited 20 mm optics:

- Fixed look-at target: (0, 0, 1) m.
- Position held at (−0.4, −4.5, 1) m through source frame 717.
- Existing quintic translation to (+0.4, −4.5, 1) m by frame 781.
- Position held through frame 797.
- Knot times copied exactly from original source frames 701, 717, 781, and 797.

The path occupies the open front aisle. All 25 reference times from frames 701–797 at stride 4 were checked, not merely the five render times:

| Quantity | Step60 inherited path on accepted ten actors |
|---|---:|
| Minimum camera-to-actor-envelope clearance | 3.170683684 m |
| Minimum camera-to-room-surface clearance | 1.000000000 m |
| Camera-depth range of all envelope corners | 2.758992696–6.478590339 m |
| Minimum normalized envelope image margin | −0.460931549 |

The existing v1 full-body camera constraint correctly rejects this ten-person use of the path. The current **v2 partial-domain contract**, with an explicit empty `framing_requirements` map for the added camera, passes `capture_cameras.sampled_clearance` for all 25 reference times and all 2,000 actor-envelope corners. This is a deliberate new partial-domain view experiment using existing architecture. It does not weaken the fixed-camera full-source framing requirements.

Conservative projected envelope categories at the five selected times are:

| Frames | Entire envelopes inside image | Envelopes crossing image boundary | Entirely outside image |
|---|---|---|---|
| 701, 725 | 001, 002, 004, 005, 006, 010 | 003, 008, 009 | 007 |
| 749 | 001, 002, 003, 004, 006, 008, 010 | 005, 007, 009 | None |
| 773, 797 | 001, 002, 003, 004, 006, 008 | 005, 007, 010 | 009 |

These categories describe conservative body envelopes, not visibility or exposure of every contained mesh point. The actual point records must retain their measured camera-domain states and first-surface classifications. No target becomes observed merely because its full envelope is in-frame.

The alternative inherited Step57 path also passes room/actor clearance under v2 but loses v1 full-body framing more strongly (minimum margin −0.949412371). There is no need to introduce it for this bounded task.

## Evidence and limits

`accepted_ten_feasibility.json` records exact hashes, input bindings, all 45 pair bounds, camera extrema and their source frames, all 25 moving-path sample details, the legacy v1 rejection, and the explicit v2 source-level clearance result. `accepted_ten_request.json` is the exact accepted request. `source_envelopes.json` and `base_envelopes.npz` preserve the reproducible envelope intermediate.

No new Blender process, native scene export, RGB rendering, physical camera test, learned identity/association, training, or source mutation was performed for this planning analysis. New native capture, camera pose/projection checks, exact source/baseline binding, and review remain required for the proposed experiment.
