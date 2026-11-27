# DanceMotion Step72 — offline runtime recovery

Run this handoff on **codiserver**. It reuses the Blender 5.0.1 installation that
already produced the accepted DanceMotion captures, stages a verified runtime on
llm-60, and launches the unchanged coverage experiment in a fresh run directory.
It does not download Blender from the Internet.

## What the returned failure established

The complete returned `step72_failure_full.zip` passed inventory, CRC, size and
SHA-256 verification. Its outer SHA-256 is:

```text
202392b6e25309e59bfb1eb26686e1a78e84ce63d1f55c25cf84fbcbf27ca4ef
```

The PyTorch/CUDA environment and frozen pose selection passed. The Blender
download request returned HTTP 403 before any Blender process, new capture,
dataset construction or training branch began. The response does not identify
which server, intermediary or request policy caused the denial.

The archive also contains the **original** Step72 launcher, not the corrected
revision 2. Its known graphics-probe directory collision would remain after
fixing the download. This recovery therefore carries the corrected package
under an explicit revision filename and checks its exact bytes before launch.
The full read-only audit is `evidence/failure_audit.json`.

## Run

Keep the downloaded recovery ZIP intact. From codiserver:

```bash
python3 -B "$HOME/Downloads/DanceMotion-Step72-Offline-Recovery.zip"
```

The ZIP verifies and installs its payload into a new directory:

```text
~/Projects/DanceMotion/recovery/step72_offline
```

An existing recovery directory is retained and causes a stop. After installation
the helper runs automatically. The host must have its working Blender 5.0.1,
Python 3, and the ordinary SSH/file-transfer tools used to reach llm-60.

## Runtime boundary

The helper asks Blender itself for the real executable, its local resources,
the loaded `bpy` module and the embedded Python location. It checks the actual
portable installation layout and file/link
boundaries before copying it. It does not infer an installation root from a
wrapper such as `/usr/bin/blender`, and it does not copy `/usr/bin` wholesale.

The transfer is checked against a file-content manifest. The new remote runtime
is passed explicitly through the existing Step72 `--blender` option. This avoids
the failed automatic-download cache entirely. Existing runs, downloaded partials
and failure archives are retained.

The copied runtime lives on llm-60 under:

```text
~/Projects/DanceMotion/runtime-recovery/step72_offline/blender
```

Discovery logs, the source manifest and transfer receipts are retained in the
installed recovery directory's `state` folder on codiserver. Preparing the copy
also creates a compressed local runtime archive there; it is excluded from the
small evidence ZIP because the manifest and receipts describe that external
runtime separately.

If the local installation cannot satisfy the portable-runtime checks, the helper
stops with the discovered paths and diagnostic evidence. It does not guess a
different Blender version, install system packages, loosen a scientific check,
or silently download a replacement.

The actual Blender graphics probe remains part of Step72. Transferring valid
files and passing a version check do not establish accelerated graphics on the
remote host.

## Frozen experiment

The included experiment is `DanceMotion-Step72-Coverage-Comparison-r2.zip`.
It is byte-identical to the corrected revision 2, with SHA-256:

```text
7336ea5aaabd89ed76cf103687454cfab3cb6cea987558555176321574ae5d68
```

Its model, source checkpoint, complete Adam state, native scenes, selected poses,
learning rate, budgets and evaluation code are unchanged. Both branches start
from the actual Step69 final checkpoint. Narrow practice uses four selected
body-state records; broad practice uses 64. Each branch receives 2,000 additional
updates and 40,000 image exposures. The 160 reserved observations come from the
complete left/right performances excluded from both training pools.

This remains a related-performance transfer experiment within one synthetic
source family. No benefit from broader practice is claimed before the run.

## Results and preservation

The fresh scientific run is named `step72_runtime_retry`. Its complete result is
either `step72_runtime_retry_full.zip` or
`step72_runtime_retry_failure_full.zip`, with a checksum sidecar. The helper
attempts to copy the complete archive back to codiserver and verify it after the
remote command returns, including a handled failure.

The local return directory is:

```text
~/Projects/DanceMotion/remote-runs/step72_runtime_retry/
```

Return the new full-run ZIP from that directory **and** its separate
`step72_recovery_evidence.zip`. The second ZIP records the actual runtime used
and the transfer/startup checks. If preparation stops before a scientific run is
launched, the evidence ZIP is retained in the recovery `state` directory instead;
return that evidence ZIP and the terminal output.

Keep the original `step72` failure and the runtime-recovery evidence. Do not clear
llm-60 until the new complete archive has been copied back and verified. If the
connection or automatic return is interrupted, use the exact recovery commands
printed by the helper; preserve the remote process/output state.

The scientific full-run archive is not rewritten by this helper. Runtime
transfer evidence is kept separately so its origin remains explicit.

## Validation scope

`evidence/failure_audit.json` records actual checks of the returned archive.
The recovery tests use controlled files and process fixtures. Their results and
limits are recorded in `evidence/recovery_checks.json`. They do not assert that
codiserver's present Blender installation is portable, that SSH transfer has
already happened, or that llm-60's native render/training run has completed.

The included experiment retains its earlier native/CPU component evidence and
the focused launch repair regression. The full accelerated capture and both
learning branches remain pending until the user executes this handoff.
