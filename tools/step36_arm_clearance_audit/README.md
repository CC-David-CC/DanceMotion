# DanceMotion — Step 36 sampled arm-clearance audit

This is a read-only diagnosis, not a self-collision implementation. The accepted mechanical model allows floor contact but not self-contact. The uploaded passive trial's final canonical pose contains crossed upper-arm axes and intersections with the torso. Final powered endpoints are clear in the existing 95-pair arm scope; the full trajectories have not yet been audited here.

## Run on codiserver

Extract `dancemotion_step36_arm_clearance_audit.py` into `~/Downloads`, then:

```bash
cd ~/Projects/DanceMotion
python3 -B ~/Downloads/dancemotion_step36_arm_clearance_audit.py
```

No installation, MuJoCo, Blender, simulation, or model change. Only a new `data/step36_arm_clearance_audit.json` is written. Existing output names are refused. For an intentional second run use `--output-name step36_arm_clearance_audit_run2`.

The script reuses `make_dancer()`, `body_capsules()`, `arm_clearance_pairs()`, and `segment_distance()` from the installed canonical source. Their source hashes are checked. It verifies the completed Step 36 report, model and source hashes, each compressed canonical trace hash, all recorded timestamps and sample counts, identity continuity, and final pose agreement. It rechecks input hashes before publishing.

## Meaning

The recorded canonical samples are at 100 Hz, plus each trial's final state. This does not inspect every 1/2 kHz integration step and is not continuous collision certification. The existing 95-pair scope covers arms against central trunk/head/pelvis and the opposite arm. It does not cover legs, soles, same-arm articulation or collarbone attachment pairs.

A negative gap means the distance between two capsule axis segments is less than the sum of their radii. `1e-9 m` is only a floating-point reporting threshold, not an acceptable production penetration budget. The script reports first sampled overlap, worst gap and witness time, and every intersecting checked pair. It never rewrites pose, controller, geometry, old trials or the old standing verdict.

`ARM_CLEARANCE_AUDIT_COMPLETE` means the audit finished, not that the body has become collision-free. Upload the new JSON report and terminal output. The next model change should qualify self-contact before dynamic arm-motion trials; gains and recorded samples must not be altered to conceal the failure.

## Validation performed in the assistant workspace

15 tests passed. Real evidence: the five final canonical states from the uploaded report. Test-only evidence: deliberately artificial short traces, not simulated physics. The actual local 100 Hz recordings have not been uploaded or scanned here. No native dynamics run was performed.
