# Step 64: three people, two different blockers, complementary views

## Bounded experiment

Preserve the two original actors and add `dancer_003`, replaying the accepted `whole_left_1000hz` recording at constant XY translation `[-2.1142857142857143, 0.0]`. The original first and second actors remain at `[0,-1.2]` and `[0,+1.2]`. Use the four unchanged room cameras and capture original frames **701, 749, 797**: **12 new RGB images**.

The third actor sits behind the first actor from the southeast camera and behind the second actor from the northeast camera. Its location comes from intersecting the existing east-camera horizontal sight lines through those two original actor positions. No camera is moved or fitted. Original timestamps, root Z, and rotations remain unchanged. This is optical obstruction among independently replayed recordings, not coupled crowd physics.

## Evidence already executed here

The unchanged `recorded_motion.compile_instances` accepted the three-instance request. The unchanged `box_stage.measure_geometry` passed over all **1,401 timestamps and 4,203 person-states**. The minimum conservative inter-actor box gap is **0.7037035668 m**. The four normalized camera margins range from **0.27327 to 0.33807**, preserving the existing full-framing requirement.

For preplanning, the actual returned Step 59 evaluated meshes at the three selected frames were read. Actor 1's local mesh topology and native world matrices were copied, renamed to actor 3, and translated by the declared XY delta. The existing Step 54 world-geometry and pinhole-query functions and Step 59 persistent material-sample and endpoint-exposure functions then measured actor 3's **414 samples across four cameras at all three times**.

This found seven samples with the required two different east-view blockers and western exposure at every selected time. The source snapshots and their hashes are recorded in `preplan_report.json`. These derived meshes are preplanning evidence; they are not a fresh native extraction of the new scene.

## Lock two useful witnesses before the native run

1. **Right lower leg:** `surface_3d9416780aec8180491fe9c5c30d9b27bb17481f6b39c0bc99c802c8ca162bf9`, on `dancer_003.right_knee_to_right_ankle.body`, local triangle 17, vertices `[16,19,18]`.
2. **Upper torso:** `surface_a3fdaf3a2c3b9f88443379cd5a84c04c44c5f9dd4bd50276f897420b61fb8ddf`, on `dancer_003.thoracic_to_chest.body`, local triangle 11, vertices `[10,13,12]`.

Both are first blocked by `dancer_002` from `room_NE` and by `dancer_001` from `room_SE` at all three timestamps. The foreign surfaces precede their targets by approximately 2.5 m. The lower-leg sample is exposed in both western views throughout. The torso sample is exposed in `room_NW` at 701 and 749, and in `room_SW` at 797; the opposite western view is self-obstructed. These sampled changes are not exact continuous transition times.

Exact addresses and expected classifications are in `design.json`. If native measurement disagrees, retain the failure and inspect the cause. Do not replace witnesses or relabel the result to obtain the intended story.

## Native completion and provenance

Build a new three-person scene through the established instance/import pipeline. Capture with the existing renderer, extract three fresh native evaluated-mesh snapshots, and measure all **1,242 persistent surface samples** and **96 joints per timestamp**. Twelve observations produce **14,904 surface queries** and **1,152 joint queries/projections**.

Verify the locked witnesses and selected-view coverage: no cameras and the two eastern cameras provide no exposure for either lock; adding a western camera provides only the exposure actually measured at that timestamp, with named contributing observation IDs. Complete truth retains all three actors in every case. Preserve joint first-hit semantics separately from material exposure.

The result establishes geometric attribution and complementary evidence for three people. It does not demonstrate image-based detection, association, tracking, learned fusion, or hidden-pose recovery. Existing accepted scenes and data remain untouched.
