# DanceMotion Step 59 — preflight portability and diagnostics repair

## What failed

The supplied Step 59 SupervisorBoundary fixture used `os.link()` to place accepted
assets under `tempfile.TemporaryDirectory()`. The project and temporary directory
need not be on the same mounted filesystem. Linux refused the hard link with
`EXDEV` before that test class could run. Even on one filesystem, a hard-linked
fixture aliases the accepted file rather than owning independent bytes.

The original workflow also ran preflight before creating the measurement output
and before entering its `failure.json` handler. Thus this failure produced only
the setup log. There was no missing native report to find: measurement had not
begun. Preserve `data/occlusion_step59_setup.buiRW4.log`.

## Correction

The test fixture copies each referenced asset into an independent file, checks
its SHA-256, and registers cleanup before staging. It uses the same copy behavior
on every filesystem; no hard-link fallback, TMPDIR override, or project relocation
is required. Expect roughly 234 MB of temporary fixture bytes for the current
accepted asset set; copies are cleaned when preflight ends.

Preflight errors are now written to a unique
`data/occlusion_step59_preflight_failure.<id>.json`, and the exact path is printed.
This deliberately does not occupy `data/occlusion_step59`, so an early failure can
be corrected and retried without deleting a result directory. After a run owns
its new measurement output, runtime failures continue using
`data/occlusion_step59/failure.json`; the native module also retains its existing
`native_failure.json` behavior. Existing outputs are never opened for failure
reporting by an occupied-output rejection. A report write failure prints a warning
and preserves the original error in the setup log.

The 99 original contract-test methods and 12 workflow-test methods are unchanged.
Five fixture-isolation tests and six failure-report tests are added. Measurement
algorithms, exposure labels, complete truth, fusion coverage, tolerances, camera
paths, original images, and the 383-file checkpoint are unchanged.

## Apply and continue

Save `DanceMotion-Step59-Preflight-Repair.zip` in `~/Downloads/` and run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step59-Preflight-Repair.zip"
test ! -L tools
mkdir tools/step59_preflight_fix

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step59-Preflight-Repair.zip" \
  tools/step59_preflight_fix

log="$(mktemp data/occlusion_step59_retry.XXXXXX.log)"
printf 'Log: %s\n' "$log"

python3 -B tools/step59_preflight_fix/apply.py --project . --apply \
  2>&1 | tee "$log"

bash tools/occlusion_step59/run.sh \
  2>&1 | tee -a "$log"
SH
```

Do not re-extract the original Step 59 ZIP over the installed tool. Do not delete
or create `data/occlusion_step59` by hand. The provided failure occurred before
that directory was allocated, so its normal name is available. If an unexpected
occupied output is found, stop and preserve it instead of bypassing the guard.

The repair stages and executes the revised 104 contract tests and 18 workflow
tests before replacing exactly five files under `tools/occlusion_step59`:

```
README.md
test_step59.py
test_workflow.py
workflow.py
SHA256SUMS.json
```

Original bytes are backed up under
`data/source_backups/step59-preflight-<unique-id>/`; a receipt is written at
`data/step59_preflight_repair.json`. Unknown edits and mixed installation states
are rejected. Publication is per-file guarded replacement with best-effort
rollback, not a project transaction or a concurrent-writer lock. Repeating the
repair alone verifies the installed receipt and backup without replacing files.

The repair does not invoke Blender. The following original `run.sh` invocation
reruns preflight, then begins the originally planned native mesh measurement.
It does not rerender RGB or rerun physics. Expect:

```
STEP59_PREFLIGHT_REPAIR_INSTALLED
...
STEP59_CONTRACT_TESTS_PASS tests=104
STEP59_WORKFLOW_CONTRACTS_PASS tests=18
STEP59_NATIVE_CONTROLS
...
ORACLE_OBSTRUCTION_SEQUENCE_VERIFIED
STEP59_RETURN_PACKAGE_CREATED ...
```

Only after the original measurement workflow completes, open:

```bash
xdg-open ~/Projects/DanceMotion/renders/occlusion_step59/index.html
```

Return `data/occlusion_step59_return.zip`, the new retry log, and your inspection
observation. On another error, send the retry log and the failure-report path
printed by the repaired workflow. Preflight diagnostics include the failed child
command and exit code; the retry log retains the full child traceback.

## Validation boundary

The old cross-filesystem failure was reproduced using a project on an overlay
filesystem and the system temporary directory on `/dev/shm`. The revised suite
passed using those different devices, and the original 383 checkpoint files were
rehashed unchanged. Failure-report and repair-publication tests use constructed
exceptions; they are not native Blender measurement evidence. Native Step 59
measurement still must run on codiserver.

References for the filesystem distinction:
- Linux link(2): https://man7.org/linux/man-pages/man2/link.2.html
- Python file copying: https://docs.python.org/3/library/shutil.html
