# Step 33 — body-segment orientation precision repair

## What failed, and what remains valid

The r2 installer completed all six scripts and installed Step 33. The canonical
192-sample ten-person phrase passed source checks. Baking completed and the
`.blend` was saved, but its readback audit rejected a body-transform error of
`7.278019467145465e-06 m`. The export is NOT verified. Keep the failed file and
log. Do not rerun the Step 33 installer or regenerate the existing source JSON.

## Diagnosis

Reconstructing the authored source locates a matching case at frame 110:
`dancer_001`, `neck_to_head`. The canonical endpoints are:

```
a = (2.3447189478058444e-05, -1.197515451204822, 1.5960608584454814)
b = (3.800061742995679e-05, -1.197515451204822, 1.7760608578571417)
```

The renderer previously rounded both endpoints to `mathutils.Vector` first,
subtracted them, and used `delta.to_track_quat("Z", "Y")`. In Blender 5.0.1's
`vec_to_quat`, the direction-to-axis angle uses a single-precision cosine and
`acos`; there is also a magnitude-based near-axis fallback. Here the computed
cosine rounds to exactly one even though the segment has a genuine lateral
component. The subsequent roll calculation does not restore the lost aiming
rotation. A float32 numerical reconstruction of that code reproduces the logged
7.278019467145465e-06 m error exactly. This is numerical reconstruction, NOT an
execution of Blender in the assistant workspace.

Primary implementation references inspected:
- https://raw.githubusercontent.com/blender/blender/v5.0.1/source/blender/blenlib/intern/math_rotation_c.cc (`vec_to_quat`)
- https://raw.githubusercontent.com/blender/blender/v5.0.1/source/blender/python/mathutils/mathutils_Vector.cc (`Vector_to_track_quat`)

## The repair

One pure `primitive_transforms.cylinder_transform` computes a midpoint,
orientation and scale from the canonical double-precision endpoints. It builds
an orthonormal frame directly and converts that frame through the largest
quaternion component. There is no acos-based small-angle recovery and no
threshold that snaps a nonzero tilt to vertical. Rounding happens at the Blender
property boundary, not before deriving the segment direction.

Local +Z points from the first endpoint to the second. Away from exact vertical,
local +Y follows projected world +Z, retaining the intended Z-track/Y-up rule.
At either exact vertical pole, roll is undefined from endpoints alone; local +X
is explicitly world +X. This is a renderer convention, not anatomical axial
rotation. Corrected aiming/roll can change the tiny facets of rendered cylinders;
no claim is made that newly rendered pixels or old triangle-hit counts must be
bit-identical. Previously saved scenes and recordings are not rewritten.

The common `set_actor` path uses this transform for both capture and inspection.
No second animation backend, per-frame correction, special case for frame 110,
or motion change is introduced. The original 1e-6 m audit threshold is unchanged.
The source rig, choreography, shoe generator, camera constructors, room,
lighting and all existing test files are unchanged.

A failed body audit now identifies the primitive, quantity, expected and actual
values; inspection readback adds frame number and person ID. The verifier never
reapplies canonical geometry to make a saved frame agree.

## Installation and local acceptance

Save `dancemotion_step33_geometry_fix.py` to `~/Downloads/`.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

python3 -u ~/Downloads/dancemotion_step33_geometry_fix.py --apply \
  2>&1 | tee data/step33_geometry_fix_install.log

blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python tests/blender_primitive_transforms.py -- \
  data/phrase_step33.json \
  2>&1 | tee data/step33_transform_probe.log

blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python src/inspection_scene.py -- \
  data/phrase_step33.json \
  --output-name phrase_step33_inspection_fixed \
  --viewport-shading rendered \
  2>&1 | tee data/phrase_step33_inspection_fixed.log
SH
```

The five-script installer preflight is targeted at the modified renderer
boundary and its observation/export contracts. It does not repeat the unchanged
room/choreography recipe-generation suites. All checks in each selected script
run in full, with r2's heartbeat and finite per-script execution budget retained.
No packages, drivers, GPU selections, network requests or training are involved.
The updater backs up the two changed modules and rejects unexpected source hashes.
Installation is not an atomic multi-file transaction; rollback is best-effort
and content-guarded. Do not edit source concurrently.

The native 39-case probe uses the real production setter/auditor on an isolated
capsule, keyframes it, saves/reopens a temporary file, and checks the saved
samples without resetting from truth. It also confirms that a deliberately
introduced 1 mm shift is rejected. It records the old native computation for
comparison but does not require that computation to fail on other builds.
The probe writes `data/step33_transform_probe_report.json`; its temporary native
file is generated and removed inside project `data/` only. It does not alter the
canonical source or existing scenes. Occupied report/output names are refused.

Expected markers, only if the respective checks pass:

```
STEP33_GEOMETRY_FIX_INSTALLED
PRIMITIVE_TRANSFORM_NATIVE_VERIFIED
...
INSPECTION_VIEWPORT_VERIFIED RENDERED
BOX_STAGE_NATIVE_VERIFIED
INSPECTION_SCENE_VERIFIED
```

The full export still checks all 192 samples and all ten people. It reuses the
existing `data/phrase_step33.json`. The `_fixed` name preserves the failed export.
A successful probe is not a substitute for a successful full-scene export.

After full verification:

```bash
blender ~/Projects/DanceMotion/scenes/phrase_step33_inspection_fixed.blend
```

Return the final terminal output and native-probe / full-export reports. On a
failure return the corresponding log. The error will now identify the actual
frame/person/primitive when the full-scene body audit fails.

## Files and evidence limits

Backed-up replacements:
- `src/render_scene.py`
- `src/inspection_scene.py`

Additions:
- `src/primitive_transforms.py`
- `tests/test_primitive_transforms.py` (19 pure tests)
- `tests/blender_primitive_transforms.py` (native probe; not a standard Python test)
- `docs/step33_geometry_fix.md`

The assistant's pure tests include the captured failing source values, exact and
near-vertical directions on both poles, independent quaternion endpoint checks,
float32 storage/composition emulation, random room-scale segments, inversion,
and all samples of all three ten-person phrase arrangements plus the original
releve sequence. They check 127,008 cylinders in that all-sample sweep.
Emulation does not cover Blender's dependency graph or native save/readback.
Blender execution and GUI playback have NOT been run in the assistant workspace.
There is no native-success claim until the local commands produce their markers.
