# Step 49 — capture the rejected optimizer problem

This is a diagnostic, **not a repaired controller**. The previous baseline runs
completed, but `balance_bend_1000hz` stopped with a KKT-residual rejection. The
failure JSON did not retain the rejected matrices, solution or numeric residual.
Do not remove the audit or increase its tolerance to get past the stop.

## Run

Save `DanceMotion-Step49-Optimizer-Capture.zip` in `~/Downloads/`, then run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step49-Optimizer-Capture.zip"
test ! -L tools
mkdir tools/step49_optimizer_probe

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step49-Optimizer-Capture.zip" \
  tools/step49_optimizer_probe

bash tools/step49_optimizer_probe/run.sh \
  2>&1 | tee data/step49_optimizer_probe_setup.log
SH
```

It uses the existing Step34 environment and the currently installed Step49 source.
No source is installed or replaced. There are no downloads or dependencies to add.

Keep `data/mujoco_step49/` intact, including its **partial candidate trace**. This
capture reads that trace and derives the failed command index from its complete
recorded prefix. It repeats only that short candidate prefix, from the original
initialization through the next command. It does not rerun either old-controller
baseline. The diagnostic is capped at 1,000 integration steps (one simulated
second), and will refuse a longer or incomplete prefix rather than truncate it.
This is a simulation budget, not a wall-clock estimate.

The source reference remains the original 12-second bend. The diagnostic's shorter
observation horizon does not retime it. The actual Step49 controller, shared
integrator, actuator audit and fall/contact observer are reused. Every previously
recorded candidate state is compared using the existing PrefixCheck, including
positions, velocities, controls, motor forces, center of mass and ground reaction.
A mismatch or different failure index stops the capture without claiming the
reported failure was reproduced.

## Read-only failure capture

The diagnostic calls the unchanged BalancePolicy. When the original audit raises
the reported error, the wrapper reads its exception traceback. It retains the
exact quadratic objective, box bounds, diagonal scaling, task matrices, returned
vector, rank, numeric residual, original target and pre-command physical state.
The original controller fails before its motor-command assignment. A separate
check confirms that the rejected call changed neither physical state nor controls.
No monkeypatch of a solver, checker, target, controller or integration function is
used. The wrapper unwinds the existing runner, closing its partial trace streams.

Only **after the simulation has stopped**, copied matrices are examined:

* Recompute the original KKT residual, with the same `2e-6` limit and bound tests.
* Compare float64 gradient arithmetic with NumPy extended precision (diagnostic
  only; extended precision may be identical to float64 on some platforms).
* Report symmetry, spectral conditioning and the scaled/unscaled objective mapping.
* Repeat the same native solver once from zero and up to four times using its
  previous vector as a warm start, on the exact same copied problem. Record every
  return code, residual, objective and acceptance result.

Those postmortem solves are **not retries inside the controller**. Their vectors
never reach `data.ctrl`, no physical timestep follows them, and none can qualify
the bend. A nonnegative native return is a free-subspace rank. The pinned engine's
source also returns that rank for iteration-limit and line-search-limit stops;
only the actual captured problem can tell us what happened in this run.

## Outputs

Expected completion:

```
STEP49_OPTIMIZER_CAPTURE_CONTRACTS_PASS
STEP49_OPTIMIZER_BIND_EXISTING_FAILURE
STEP49_OPTIMIZER_PREFIX ... old_baselines_rerun=False
STEP36_TRIAL candidate_prefix ...
STEP47_FAILED_PREFIX_REPRODUCED ...
OPTIMIZER_REJECTION_CAPTURED
KKT residual: ... | unchanged limit: 2e-06
Return package: .../data/mujoco_step49_optimizer_probe_return.zip
```

The returned ZIP contains `report.json`, `rejected_problem.npz`,
`postmortem_vectors.npz`, `captured_state.json`, the original model and failure
receipt, and the short reproduction streams. Numeric NPZ files contain no pickle
objects and can be loaded with `numpy.load(..., allow_pickle=False)`.

`OPTIMIZER_REJECTION_NOT_REPRODUCED` is also a reportable result, not permission to
continue the full comparison. It preserves the short repeat in the same return
ZIP. An unexpected failure writes `failure.json` when possible and prints
`STEP49_OPTIMIZER_CAPTURE_STOP`; retain partial outputs.

Do **not** open the normal experiment replay for this diagnostic. It is not a
completed bend, and it does not write a normal motion-success report. Send
`data/mujoco_step49_optimizer_probe_return.zip` and the terminal output. On an
unexpected stop send the capture log and its `failure.json` instead.

## Scope of validation

The accompanying validation JSON states the tests actually executed in the
assistant workspace. Constructed solver-return fixtures test capture, invariants
and reporting; they are not native optimization or physical balance evidence.
The original 55 Step49 tests are not weakened or rewritten. No new tolerance,
controller fallback, force clipping, reference change or mechanical change is
included. The complete rejected QP is necessary before selecting a numerical
repair rather than guessing from a generic ValueError.

## Primary API/source references

* https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html#mju-boxqp
* https://raw.githubusercontent.com/google-deepmind/mujoco/3.14.0/src/engine/engine_util_solve.c
