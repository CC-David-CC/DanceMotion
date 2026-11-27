# DanceMotion: the next experiments

## Decision

Run the **single-dancer pose atlas now**. Then test a short three-dancer obstruction arrangement and a bounded ten-dancer crowd case. Prepare independent motion episodes before interpreting a learned model's held-out performance. Use **llm-49, the RTX 4090 24 GB host**, for the first small model if its current training environment is ready. Keep **llm-60, the RTX PRO 6000 Blackwell 96 GB host**, available for workloads whose measured memory or temporal-context requirements justify it. **No camera purchase is needed for the current work.**

These are different experimental questions. Pose variety tests the movement repertoire; adding people tests instance handling and obstruction; training tests whether images contain learnable signals; real recordings test transfer. Each should produce evidence that determines the next bounded change.

## 1. One dancer and more poses: Step 63

The accepted two-person scene uses two retained Step 50 performances: `whole_left_1000hz` and `whole_right_1000hz`. Each contains 1,401 original samples at 100 Hz. Recent camera experiments concentrate on a short excerpt. Step 63 examines the full existing recordings and selects **six original timestamps per performance**, producing **48 native RGB images across the four fixed cameras**.

Each performance is shown separately. Its original world placement, full root trajectory, local rotations, and stored timestamps remain intact. Removing the other actor isolates that performance; it does not authorize recentering the actor, fitting new cameras, or rebuilding its movement from a convenient pose description. The existing instance compiler, Blender inspection pipeline, and native capture path provide the scenes and images.

Selection compares root-relative joint positions in world-aligned axes. Removing root translation applies only to the selection metric; the rendered actor retains its complete original placement. The earliest sample seeds deterministic farthest-point selection. Further choices maximize distance from the current selected set. The report measures every original sample's distance to its nearest selected representative, including per-joint residuals and movement ranges.

Six selected timestamps do not guarantee six substantially different poses. Duplicate or nearly identical states retain their measured zero or small novelty. No arbitrary diversity threshold turns this atlas into a pass/fail judgment about the repertoire. Joint-center distances also cannot describe every rotation, contact, speed, or dynamic property.

**The decision after this run:** do these recordings contain useful positional variation, which body regions change least, and what movement should a future independently generated episode add? Step 63 samples accepted physics; it introduces no new choreography or simulation. Its capture annotations contain geometric projections. **It does not measure visibility or establish new surface-exposure labels.**

## 2. Three dancers: a controlled obstruction question

Three people allow front/middle/back arrangements and competing obstruction explanations that are easier to inspect than a dense crowd. The next population experiment should be a short retained-motion segment with a small number of planned placements and the existing cameras.

Measure which actor actually blocks a persistent target from each view, and whether a complementary view supplies current evidence. Preserve complete targets for all three actors when one disappears from a view. Keep valid empty-body images distinct from missing observations. Keep exposed, self-obstructed, other-person-obstructed, outside-domain, and unresolved classifications separate.

Simulator instance IDs establish truth and provenance. They do not demonstrate that an image-based model can associate identities across views or time. An identity test therefore needs predictions later; the generator first supplies the scenes, labels, and failure cases against which such predictions can be evaluated.

**The next decision:** can the existing measurement and attribution model express these arrangements without special cases? Desired occlusion must be confirmed from geometry; placement alone is not evidence that it occurred. Independently replayed recordings remain independently replayed recordings, even when their images overlap.

## 3. Ten dancers: extend existing capacity

Ten-person support already exists. The Step 52 native smoke capture recorded **12 images and 3,840 joint projections**; the project also contains earlier Step 54 obstruction work. Relevant retained artifacts include `data/capture_step52_ten_smoke/`, `data/physics_step52_ten_inspection_report.json`, and `scenes/physics_step52_ten_inspection.blend`.

The useful next ten-person task is a short crowd stress experiment: complete target retention, per-person evidence coverage, small image-space bodies, competing obstructions, processing time, and memory consumption. Reuse existing capability and add the specific missing evidence.

Ten instances assembled from two source performances still contain two source performances. They establish neither ten independent movement repertoires nor coupled multi-person physics. A larger crowd should not substitute for new movement episodes. Keep the first dense run small enough to inspect failures individually before increasing duration or rendering volume.

## 4. Train a small model after defining independent episodes

The first learned baseline should answer a narrow question: **can a small model trained from scratch predict the 32 projected joint locations from an ordinary, fully framed single-person RGB image?** A modest convolutional model is sufficient as an initial proposal; choose its exact size and image resolution through a measured memory and throughput check. No installed pretrained pose weights or large pretraining run is required.

Use image pixels as inputs. Simulator joint coordinates, exact camera poses, room labels, persistent actor IDs, and hidden truth remain supervision or evaluation information. Retain complete labels without clamping off-image coordinates. A target joint can have a known geometric position while its image evidence is absent or ambiguous; ground truth is not a visibility claim.

Begin with a tiny intentional overfit check to test decoding, coordinate transforms, losses, gradients, and checkpoint recovery. Then compare a bounded training run with a simple training-set mean-pose baseline on genuinely held-out episodes. Report per-joint error and the distribution of failures, not only one average. The overfit check diagnoses implementation; it does not establish generalization.

**All current left/right performances, their frames, camera views, isolated-actor derivatives, and crowd compositions belong to the same parent experiment.** Do not manufacture train/test independence by dividing those derivatives. New episodes must contain deliberately different motion conditions, be recorded through the established physics workflow, and retain new provenance; a new filename or a rerun of the same deterministic performance is not new motion diversity. Keep shared source recordings and their derived observations within one split. Grouped evaluation is the relevant principle: scikit-learn documents separating entire dependent groups when assessing performance on unseen groups. [1]

The 4090 is the proposed first training host because this task can be deliberately small; actual memory and speed remain to be measured. Move to the 96 GB host when resolution, batch size, or multiview/temporal context creates a demonstrated need. Do not displace existing workloads without authorization.

## 5. Real cameras: use them to measure transfer later

Real images will be necessary before claiming real-world performance. They are not necessary to establish the present generator, supervision contracts, or first synthetic baseline.

Synthetic-human research provides precedent for useful transfer: SURREAL trained on rendered human sequences and evaluated depth and body-part predictions on real images. Its source motions came from motion capture, so it does not establish that DanceMotion's present repertoire is sufficient. [2] Domain-randomization research also demonstrates simulation-to-real transfer for a specific object-localization task; it motivates controlled variation, not a guarantee for dance estimation. [3]

Once a synthetic baseline exists, define a small real evaluation: what outputs can be measured reliably, how synchronization and calibration affect the result, and which motion conditions are missing. Available cameras can support an initial pilot. Purchase decisions should follow measured requirements for frame timing, shutter behavior, resolution, and coverage.

## Primary references

1. scikit-learn, *Cross-validation iterators for grouped data*: https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data
2. Varol et al., *Learning from Synthetic Humans* (SURREAL): https://arxiv.org/abs/1701.01370
3. Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*: https://arxiv.org/abs/1703.06907

Project-specific facts above come from the accepted DanceMotion records and the Step 62 return; the public references support the experimental methodology, not the status of this project. Population experiments and training are future work. This package executes the Step 63 atlas only.
