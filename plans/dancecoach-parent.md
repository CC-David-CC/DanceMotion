# Dance Coach Lab

Build an evidence-linked conversational coach. Start with free-form chat about a finished performance and finish with a live room rehearsal. Serve permanent numbered milestones under /dancecoach/. Preserve /dancemotion/. This is the parent objective for Codex. Completing a child experiment keeps the parent open.

## Product priority

The immediate deliverable is a checked dataset. The existing recorder, coach pages and experimental checkpoints are prior work. The long-term destination is the real-room rehearsal. Use this order for current work.

| Order | Work | Evidence to carry forward |
|---|---|---|
| 1 · Synthetic data (active) | Qualify basic generated motions under MuJoCo, preserve the generator target and realized motion, and check synchronized Blender views and labels across cameras and rigs. | Versioned motion sources, physical trials, distinct performance counts, verified image/label joins and coverage gaps. |
| 2 · Real capture | Record a pilot of the same defined actions with permission. Start with two phones and retain each single view. | Original recordings, camera and session associations, capture timing and ownership. |
| 3 · Professional annotation | Have dance professionals label the real intervals, dancer, side, action, visibility and relevant technique observations. | Labels with annotator, rubric version, time interval, view and uncertainty. Keep hidden or unjudgeable features explicit. |
| 4 · Repeat collection and check annotation | Use coverage gaps and disagreements to guide more synthetic and real captures. Obtain further professional annotations, independently relabel a shared subset, adjudicate differences and record revisions. | Successive data versions, disagreement by label and view, resolved and unresolved examples, and a reviewed reference set. |
| 5 · Model development | Decide which tasks the checked annotations support, freeze evaluation partitions by performer and session, then train and evaluate. | A documented data-readiness decision and evaluation protocol before new training. |

Simulation provides reference geometry and loads. Professional judgments about real dancers have a different provenance. Keep both identifiable through later collection rounds. Parallelize rendering, label generation and data checks within the active stage.

## Synthetic pipeline workstream

Deliver typed motion → generated reference → free-root actuated MuJoCo → synchronized Blender cameras in multiple scenes → verified RGB and world-space labels. Save generated targets even when the requested movement fails. Assess action fidelity and physical support separately from capture correctness. The immediate queue covers the five basic standing motions across fixed and moving cameras, then qualified lower-body motion. Preserve clean synchronized exposures. In the later model stage, apply lag and frame loss only to training inputs and compare four-, two- and one-view recovery on held-out performances.

The current gate is balance and driven-motion fidelity across physical rig proportions. Use the same controller on stand, left raise, right raise, open arms and two right-hand waves. Check the action, root travel, loaded foot contacts and full-body tracking for every rig. The requested hardware-oriented gate is less than 0.01 m Euclidean world-position error at every tracked joint and every frame, including the final pose. Use a single registration per take. Save source-to-rig fitting error and motor execution error separately. A passing mean or a match after re-centering on the shoulder cannot close this gate. Select a measured segment-mass profile after sizing the rig. Sample mass variations between runs, freeze the mass and inertia through each clip, and record the seed, compiled rig and realized masses. Require controller qualification across sizes for claims about faithful physical reproduction across sizes.

Fresh prompt-studio takes use the adult MRI mass profile. Pass `--vary-mass` to sample a new distribution once in a new take directory, or `--mass-seed N` to replay a specific draw. Retries reuse the saved draw. The archived engineering-mass controller remains reproducible with `--mass-profile legacy`.

The prompt capture entry point is `dancecoach/dataset/prompt_studio.py`. The first two-room evidence run is `dancecoach/dataset/prompt-studio/raise-right/`. The paired controller comparison is `dancecoach/dataset/prompt-studio/raise-right-fit/`. The baseline preview samples at 25 Hz. The fitted run saves every 50 Hz pose as synchronized RGB in both rooms. Each run retains native model output, the physical trajectory and contact loads, calibrated PNGs, paired sample records and a four-view MP4. Group both rooms, all cameras and controller variants of a generated performance together for dataset splitting.

From the repository root, run a new prompt with a new output directory. The skill selects the evaluator. MotionGPT receives the prompt text itself.

```sh
uv run --offline --with scipy --with numpy --with mujoco --with pillow python dancecoach/dataset/prompt_studio.py \
  dancecoach/dataset/prompt-studio/my-raise --skill raise-right --fit-arms --seed 261125202 \
  --prompt 'Generate motion: a standing person slowly lifts the right hand overhead and lowers it.'
```

## First release

Ship /dancecoach/0/ and /dancecoach/1/ together. Render and verify a short continuous performance. Prefer a turn and two repetitions with a measurable difference; explicitly author and verify every advertised event. Verify video duration, frames, cue times, event intervals, track identity and measurements against the source. A saved Blender scene is input to this gate. Capture a versioned public fixture, timestamped session record and question suite. Page 01 identifies its evidence as the verified reference record.

Use an actual language model with scoped retrieval, visitor-written questions and persistent per-session dialogue context. Test “Show me the second one”, “What happened immediately before that?” and “Compare it with the first”. Check the selected repetition, answer, units and seek target after each turn. Test paraphrases and an unsupported question. Availability requires a browser test against the deployed URL exercising the advertised interaction.

## Shared contract

Bind media, scene assets, observations, events, measurements, corrections, requested changes and answer claims to session, subject/track, interval, evidence pointers, producer/version and uncertainty. Retain camera/view, capture and availability times, measurement units, coordinate frame, method and cue/beat anchor where applicable. Resolve left/right in the view at the referenced time; follow the identified person thereafter or clarify ambiguous identity. Keep absolute time for seeking and cue-relative time for comparison. Preserve measured timing differences through alignment. Record corrections as superseding earlier interpretations. Link each coaching request to its original repetition, supporting evidence, requested change and retry.

For comparisons across body sizes, retain the original observations and report the normalization used for each dancer and side. For wrist rise, use the visible upper arm plus forearm in a single view and distinguish projected units from calibrated 3D measurements. Exercise uniform size changes and different limb proportions separately.

## Visitor sequence and engineering gates

|Page|Interaction required to publish|Dependency|
|---|---|---|
|00 Index|Navigate verified releases in order, distinguish planned pages, see reproducible evidence and versions|01 for first public release|
|01 Reference conversation|Chat freely about finished performance, resolve follow-ups, seek evidence|Verified media + reference record + model/retrieval|
|02 RGB-only conversation|Ask the same questions, freeze answers, then reveal and score discrepancies|01 fixture + isolated observer + model bundle|
|03 Phone capture|Record → local replay → keep draft → explicit private submission; test interruption and reload on a physical phone|Private storage + recorder|
|04 Personal take|Submit a take and discuss recovered observations linked to its frames|02 observer + 03 + inference worker|
|05 Compare repetitions|Compare timing to a declared cue and height in defensible units, or explain uncertainty|Temporal segmentation + measurements|
|06 Motion laboratory|Trace a Kimodo seed through Blender/MuJoCo; inspect a known room, rig, turn, crossed limbs and collisions; switch mesh/Gaussian appearance with identical pose, time, camera, identity and collision state|Parallel generation, representation and physics lanes|
|07 Several dancers|Follow a track through occlusion, clarification and correction|Identity and visibility evaluation|
|08 Reconstructed room|Navigate recovered cameras, reconstructed room appearance and tracked dancers on the same session timeline|Calibration, synchronization, camera motion, mesh/Gaussian reconstruction|
|09 Live room chat|Ask about now and earlier events from one or more stationary/moving phones; show timestamps and lag|Private streaming + incremental observer + retrieval|
|10 Coach a rehearsal|Complete the integrated rehearsal below on a real session|01–09 capabilities + teacher-reviewed rubric|

For 02, run the observer and its tools with access only to declared RGB inputs and explicitly supplied calibration, if any. Isolate files, indexes, caches, service identities and dialogue history from Page 01 and evaluator truth. Commit recovered records, then answers to the fixed questions, then allow the evaluator to open the reference. Record input manifest and hashes. Test denied truth access and cross-page session isolation.

## Parallel queues

Schedule these workstreams by the data stages above. Motion generation, physics qualification, rendering and label checks can run in parallel now. Resume model and coaching work when the reviewed dataset supports it.

- Model provenance and serving: establish reproducible inference for the verified Step 69 checkpoint bundled with Step 72 (update 2000, fit_goal_met false). Separately inventory the later narrow/broad runs (2000 additional Adam updates each). Deliver clean-environment inference, exact preprocessing, coordinates and joints, hashes, representative input/expected output, evaluation and limitations. Compare candidates on withheld whole performances.
- Kimodo: verify gated access and model revisions, run one authentic inference, then 20 four-second seeded SOMA clips across two motion families. Save native arrays, prompts, seeds and hashes. Assemble six nested 1/3/10-person scenes with stable assignments. Fork into Blender capture (240 images, calibration, 86,240 projections, first-surface ownership) and six native MuJoCo models with full-rate qpos/qvel. Join both at per-scene verification, final inventory/report and functional offline gallery.
- Physics: qualify actuated flat → demi-pointe → flat under gravity and contact. Save controller, realized trajectories, contacts, heel height, drift and phase timing. Score intended-versus-realized and realized-versus-recovered separately. Kinematic replay and dynamic qualification have independent gates.
- Room representation: shared coordinates, explicit collision proxies and common animation; test the Page 06 appearance switch, then reuse the relationships with recovered geometry and cameras on Page 08.
- Capture and storage: private accounts, local drafts, explicit upload, job receipts, access checks, deletion and private derived-artifact lifecycle. Integrate account-backed Files storage. Preserve public synthetic fixtures and releases independently.
- Operations: persist queue rows with dependency IDs, resource needs, input hashes, attempts, state, artifacts and acceptance evidence. Inspect llm-49 and llm-60 workloads and measure memory before assigning inference, generation, training or evaluation. Separate CPU rendering, generation, training, live inference and verification. Use box-webhost for the site/API. Keep page availability independent of engineering order.

## Parent completion

Freeze thresholds and question set before evaluation. Measure correct dancer/event/repetition, evidence interval overlap, comparison correctness, uncertainty/abstention and teacher-rated feedback on the relevant interval. Measure observation freshness (capture to availability and age of evidence at answer) separately from user question to answer latency.

One invited live rehearsal must demonstrate: dancer performs → user asks about earlier event → coach resolves dancer and links interval → reviewer corrects identity or interpretation → coach carries correction forward → qualified feedback names a specific change → dancer retries → user asks whether that change happened → coach compares the correct repetitions, links both and distinguishes supported from uncertain findings. Save permission-appropriate acceptance evidence. Permanent demonstration history does not require retaining private recordings.

## Model-driven physical performance gate

For the preferred Page 1 performance, generate a target with Kimodo and retarget it to the actuated DanceMotion rig. Save the generated clip, seed, skeleton map, timebase, coordinate conversion and unreachable targets. Use desired joint motion as controller input. Integrate the free-root body in MuJoCo with gravity, floor contact and bounded actuator commands. Initialize once and record actual states after stepping; do not reset the body to its reference each frame. Inspect support changes, slip, penetration, actuator saturation, falls and tracking error. Retain failed takes as diagnostics. Render the realized states, measure the realized event intervals and heights, and regenerate both chat records and blinded evaluation for that footage. Keep desired and realized trajectories separately inspectable. The authored planted-foot fixture remains a retrospective chat test while this gate is open.

## Simulation qualification · written instructions to simulated performances

Start with a typed instruction for one dancer, such as “stand in place and wave your right hand twice.” Save the exact prompt, seed, generator revision and checkpoint digest. Define the action checks before generation: side, repetition count, interval, and standing support. Generate the target, retarget it to the free-root actuated rig, run MuJoCo with bounded actuators and contacts, and score the realized trajectory against both the instruction and the physical criteria. Keep failed attempts with their measurements. Render the accepted realized motion through Blender from calibrated synchronized views and verify projections against its world-space joints. Bind the outputs to the same performance and dancer IDs. Then extend to walking, independently generated dancers, multiple rooms and camera rigs. Split by source performance before using views or composed scenes for fusion training. Typed input suffices for this milestone.

Use 50 Hz capture and 50 fps synchronized playback for new simulated dance phrases. Record the native generator rate and simulation timestep separately. Derive event intervals from the captured timebase. Keep prior camera benchmarks associated with their original media and sampling rates.

## Camera and performance coverage

Plan capacity for thousands of distinct qualified simulated performances and up to 1,000 camera configurations per performance. A configuration can be a stationary camera or a continuous moving-camera path. Count unique performances, rigs, paths, views and rendered frames separately. Deduplicate source trajectories before assigning splits. Reused and composed performances inherit the split of every contributing source.

Start with a measured coverage ladder. Hold the training update budget fixed when comparing data diversity. Independently expand the number of performances and the number of cameras per performance, then test the interaction. Freeze disjoint evaluation banks for unseen motions, unseen camera rigs and paths, and both together. Keep a separate real-room test. Record sample counts, event timing, joint localization, track identity, abstention and error by subject scale and occlusion. Select subsequent queue sizes from observed learning curves, render throughput, storage and GPU cost.

Generate camera manifests independently of motion generation. Sample azimuth, elevation, distance, focal length and framing for static rigs. Generate continuous orbit, pan, dolly, handheld and tracking paths at 50 Hz, including partial coverage and re-entry. Save time-indexed intrinsics and extrinsics, synchronization, visibility and image coordinates. Cross static and moving cameras at matched subject scale. Reuse each accepted world-space performance across cameras without rerunning physics. Sample combinations in deterministic, resumable shards and preserve synchronized view groups for fusion. Benchmark supplied calibration and recovered calibration separately. Queue a full cross product only when measured coverage or an explicit experiment calls for it.

See the [decision record, current evidence and dependency queue](dancecoach-status.md).
