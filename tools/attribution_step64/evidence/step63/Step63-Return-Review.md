# DanceMotion — Step 63 return-evidence review

**Decision: Step 63 is complete.** The returned native evidence passes the review described below, and the user has explicitly visually approved the new atlas. No additional capture, rerun, or visual-approval gate is required.

## Result established

The two accepted recorded performances now each have a one-dancer atlas. Each atlas contains six original sampled poses viewed through the same four fixed cameras. The result is **48 native RGB images, 384 timestamped joint targets, and 1,536 image projection records**. These counts describe case/timestamp/joint records, not 384 distinct physical joint locations or new independent performances.

Both performances selected the same original frames:

| Original frame | Exact recorded time (seconds) |
|---|---:|
| 1 | 0.0 |
| 402 | 4.009999999999674 |
| 551 | 5.500000000000171 |
| 649 | 6.480000000000499 |
| 743 | 7.420000000000813 |
| 877 | 8.760000000000584 |

The selection and coverage calculations use **all 1,401 original samples in each source performance**, not just the captured timestamps. The sparse atlas is displayed chronologically; it is not a uniformly sampled video.

## Checks newly executed for this return

`audit_step63.py` produced `return_audit.json` with **127 passing check groups and zero failures**.

- The return ZIP passes its CRC check and has the exact manifest inventory: **96 payload files plus the manifest**, with no duplicate archive paths. Every payload SHA-256 matches.
- The installed Step 63 package matches the original delivered package byte for byte. Its **18 manifest-listed source/document/evidence files** match their package hashes.
- **55 of 57 accepted checkpoint files** were available and freshly rehashed; all match. The two unavailable historical files are identified below rather than claimed as freshly checked.
- Both singleton source clips reconstruct exactly from the accepted, hash-bound recording inputs. **All 2,802 actor states and their original timestamps** match the corresponding actors in the previously accepted two-dancer scene. Stage configuration, original placements, identities, rotations, and source provenance are retained.
- Root-relative forward-kinematic features were regenerated for all source samples. The **entire deterministic selection and coverage output reproduces exactly**, including selected frames, per-source assignments, per-joint statistics, movement ranges, and selection order.
- Import receipts bind the exact composed recordings. The native inspection reports bind the expected singleton sources and retain the complete 1,401-sample readback counts, fixed cameras, Blender 5.0.1 profile, and unchanged geometry/projection tolerances.
- All **48 PNGs fully decode as 1280 × 720 RGB** and match their annotation byte counts, SHA-256 values, and archive hashes.
- All **384 selected joint targets** reproduce exactly from the recorded states using the accepted kinematic/body implementation, including identity and recording-sample provenance.
- All **1,536 image projections** recompute from the returned native camera signatures with a separately implemented matrix inversion and pinhole projection. The maximum difference from stored labels is **2.3437142008433856e-13 pixels**.
- The stored Blender projection witnesses reproduce both reported maxima exactly. The ideal camera-rig projection maxima also reproduce exactly.
- Each sampled state has one consistent native scene fingerprint shared by its four images. All labels retain valid fixed-camera image/clip flags, and the original full-framing requirement remains satisfied.
- Capture schedules preserve exact original timestamps with no interpolation or presentation frame rate. Capture records retain zero simulation steps, no animation rebuild, and no saved-scene modification.
- Both capture preview pages and the combined atlas page reconstruct exactly. All local links in the atlas resolve to returned files. All eight command logs are hash-bound and associated with successful subprocess results.

## Numerical result

| Measurement | Left performance | Right performance |
|---|---:|---:|
| Original source states compared | 1,401 | 1,401 |
| Captured images | 24 | 24 |
| Timestamped joint targets | 192 | 192 |
| Image projections | 768 | 768 |
| Maximum discrepancy against recorded Blender projection | 0.00006129900709264537 px | 0.00006834626630914146 px |
| Maximum discrepancy against the ideal source camera rig | 0.00013924822290959597 px | 0.00017267449187145385 px |
| Required projection limit | 0.002 px | 0.002 px |
| Mean nearest selected-pose RMS over all source samples | 0.01898060230076358 m | 0.01898060230076489 m |
| Maximum nearest selected-pose RMS | 0.0550980680864028 m | 0.05509806808642049 m |
| Worst individual joint residual to its pose's selected representative | 0.149855621568333 m | 0.14985562156842233 m |

The coverage figures mean that the selected poses are, on average, about **1.90 cm RMS per joint** from the full recordings' root-relative poses. The worst pose has about **5.51 cm RMS** error to its nearest representative, and the worst single joint residual is about **14.99 cm**. These are descriptive approximation measurements within the two recordings. No coverage threshold was invented or relaxed to turn them into a broader diversity claim.

## Native evidence and approval remain separate

The user ran the native workflow and approved the resulting atlas. This review independently checks returned bytes, source-state fidelity, numerical projections, and reproducibility of the selection and report content. **No fresh Blender render, physics simulation, scene extraction, or `.blend` readback was executed here.** The accepted kinematic/body model was reused; this is not a second independent anatomical model.

The returned report's `visual_review` field still says `pending_for_new_step63_images` because the file was written before the user's subsequent approval. It is preserved as historical run data. The current review records that approval as complete.

## Files deliberately not claimed as freshly verified

The return contract excludes the two new native `.blend` files. Their hash-bound inspection reports and capture witnesses were checked; their native bytes were not:

- `scenes/physics_step63_left_inspection.blend`, SHA-256 `a894a5df56105262f7cb86b05d9a7f68acbc1611b64261854dc321e5e765520f`.
- `scenes/physics_step63_right_inspection.blend`, SHA-256 `5e40838dfe5c4b956acb11d141203c714ec7b608eb5c016d4aac903765b3261d`.

Two historical checkpoint files were unavailable for a fresh hash check: the already accepted `data/occlusion_step61/report.json` and `scenes/physics_step52_inspection.blend`. Their expected hashes remain consistent in the checkpoint, plan, native run report, and return manifest. Their prior acceptance is preserved; it is not represented as a fresh verification. Three historical capture-package ancillary files (`README.md`, `run.sh`, and `test_capture.py`) also remain declared implementation references rather than freshly rehashed bytes. The actual production capture/verification modules used by this workflow were available and hash-checked.

These limitations do not require repeating the successful local run or withholding closure of the returned atlas.

## Scope of the scientific conclusion

Step 63 establishes a reproducible, visually approved **single-dancer pose atlas from two existing related performances**. The scenes remove the other dancer while retaining the chosen actor's original recorded states and placement. Removing an actor changes the optical fixture, including potential shadows and occlusion; it does not create new movement.

Both performances retain the same parent experiment lineage. The return establishes no independent held-out motion split, new choreography, broader human movement coverage, continuous-time contact guarantee, image-based joint detector, hidden-pose completion, learned camera estimation, tracking, or fusion. Those remain separate experiments.

## Reproduction artifact

`audit_step63.py` is the read-only audit used here; `return_audit.json` records all 127 check groups, exact metrics, available/unavailable source bindings, and limits. It requires Python, Pillow, the returned archive, the original Step 63 package, and the surviving accepted source/recording files. No accepted project artifact was changed during review.
