# DanceMotion Step 49 revision 2 — square-root bounded least squares

## Action

Save `DanceMotion-Step49-Support-Aware-Control-r2.zip` under `~/Downloads`.
From codiserver:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
test -f "$HOME/Downloads/DanceMotion-Step49-Support-Aware-Control-r2.zip"
test ! -L tools
mkdir tools/mujoco_step49_r2
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step49-Support-Aware-Control-r2.zip" \
  tools/mujoco_step49_r2
bash tools/mujoco_step49_r2/run.sh \
  2>&1 | tee data/mujoco_step49_r2_setup.log
SH
```

This revision requires the already-installed Step 49 controller boundary.
It performs **no installation or replacement of existing files**. The exact
existing runner/observer migration, backups, and receipt are verified. The two
`payload/` files describe that accepted migration; they are not installed.
Keep the original `tools/mujoco_step49`, `data/mujoco_step49`, optimizer capture,
and all earlier results untouched. New data goes only into
`data/mujoco_step49_r2` and `data/mujoco_step49_r2_return.zip`.
Existing output paths cause a stop. Do not delete them to bypass the guard.

No package download, SciPy installation, GPU use, Blender work, rendering, or
training. Uses the existing Python, NumPy and pinned MuJoCo 3.14.0 environment.
The wrapper limits BLAS threads in its subprocesses only.

## What the captured problem establishes

The exact rejected solve occurred at 0.014 s: 35 motor variables plus 40
nonnegative friction-ray variables for ten available contact points. The
independent KKT residual was 0.5162797137709769 against the unchanged 2e-6 limit.
The failed command was not applied. The repeated same-problem native solves
and warm starts did not pass. This was a numerical execution failure before
the bend, not a measured failed bend by the new controller.

The existing controller objective already is regularized, bounded least squares:

```
minimize 0.5*||A*x-y||^2 + 0.5*lambda*||x||^2
subject to original_lower <= x <= original_upper
lambda = 0.001
```

The previous implementation formed `H = A.T @ A + lambda*I` and then called
`mju_boxQP` on a diagonally rescaled Hessian. The captured Hessian is extremely
ill-conditioned (roughly 3e12 unscaled and 1e13 in those solver coordinates).
The native return count is not a convergence certificate. The recorded data
establish stagnation; they do not identify the exact internal native exit path.

Revision 2 solves the **same objective and same box** using the square-root
matrix `[A; sqrt(lambda)*I]` and right-hand side `[y; 0]`. It uses one feasible
active-set algorithm and `numpy.linalg.lstsq` (SVD) for free subproblems.
It does not solve the normal equations, raise regularization, change weights,
relax any constraints, discard weak modes, or run an alternate fallback solver.
The free system must retain numerical rank; nonconvergence raises an error.

The contact-ray representation and its nonnegative bounds are unchanged.
Effort regularization is retained as actual residual rows, not reconstructed
from an approximate Cholesky factor. Bound constraints are handled *inside*
the optimization. Independently computed torque commands are not clipped into
apparent validity afterward.

`solve_native(mj,p)` is replaced by `solve_bounded(p)` in this revision. The
policy and zero-step probe call the new numerical boundary. This is an explicit
replacement of one solver, not a retry layer or per-contact special case.
The old package remains as immutable experiment history.

## Acceptance checks are unchanged

`PROFILE`, `problem`, `check_solution`, the force-ray construction and the
motor-command conversion are unchanged from Step 49. The original independent
`check_solution` runs on every proposed solution, in its original coordinates,
with its original 2e-6 KKT limit, original bound checks, and no result repair.
The solver's internal factored-gradient target is 2e-8, stricter than that final
audit, not a substitute for it. A rank error, operation-budget exhaustion, or
failed final audit stops execution; no rejected command is applied.

A fixed budget of `8*n+32` free subproblem solves bounds each call. This is a
numerical work budget, not a guarantee of real-time throughput or convergence
for arbitrary future contact sets. The captured 75-variable case is bundled
as an immutable numeric-only regression fixture. It is solved before any new
native trial. The original bad vector must still fail the unchanged audit.

## Physical experiment remains unchanged

Four continuous twelve-second trials, at most 72,000 integration steps:

| Trial | Law | Rate |
|---|---|---:|
| old_bend_1000hz | Original servo | 1,000 Hz |
| old_bend_2000hz | Original servo | 2,000 Hz |
| balance_bend_1000hz | Same support-aware objective, repaired numerical method | 1,000 Hz |
| balance_bend_2000hz | Same support-aware objective, repaired numerical method | 2,000 Hz |

The two old-controller runs intentionally execute again through the same shared
runner. Their complete Step 47 traces and canonical digests must reproduce
before the candidate starts. The reference remains the 30-degree knee bend,
15-degree hips/ankles, neutral upper body, and original twelve-second schedule.
Masses, motor torque limits, damping, floor law and 5 ms self-contact law stay
unchanged. Numerical precision may change candidate commands even before 14 ms;
the failed candidate is not used as a physical reference or continued in place.

No invisible root forces, proposed-contact force injection, welded feet,
state resets, output smoothing, or automatic gain tuning is introduced.
Actual contact still comes from the existing compliant MuJoCo model. Proposed
loads remain predictions, not applied forces. Internal self-contact/limit
forces remain outside the controller predictor as previously declared.

The same physical runner, observer, recorder, and movement scorer are reused.
Both candidate timesteps must pass all original criteria. A fall is retained
through the fixed horizon, unless numerical/state integrity forces a stop.
The old landing-penetration defect is not repaired by a numerical solver change.

## Progress and replay

```
STEP49_R2_SQUARE_ROOT_NUMERICAL_TESTS
CAPTURED_QP_REPAIR_VERIFIED ... original_limit=2e-06 simulation_steps=0
STEP49_R2_POLICY_AND_SHARED_RUNNER_TESTS
STEP49_CONTRACT_TESTS_PASS
STEP49_R2_NATIVE_CONTROLLER_COMPARISON
STEP49_BIND_ACCEPTED_SUPPORT_AND_FAILED_BEND
CAPTURED_QP_REPAIR_VERIFIED ...
MUJOCO_ACTUATION_VERIFIED ...
BALANCE_POLICY_NATIVE_CONTROLS_VERIFIED simulation_steps=0
STEP49_RUN old_bend_1000hz ...
STEP49_OLD_CONTROLLER_REPRODUCED ...
STEP49_RUN old_bend_2000hz ...
STEP49_OLD_CONTROLLER_REPRODUCED ...
STEP49_RUN balance_bend_1000hz ...
STEP49_RUN balance_bend_2000hz ...
SUPPORT_AWARE_CONTROL_EXPERIMENT_COMPLETE
```

Inherited `STEP36`/`STEP47`/`STEP49` messages are expected from unchanged paths.
The outcome remains `BOUNDED_SUPPORT_AWARE_BEND_ESTABLISHED` or
`SUPPORT_AWARE_BEND_NOT_ESTABLISHED`. Solving the captured matrix is NOT either
of those outcomes.

Only after the experiment-completion marker:

```bash
cd ~/Projects/DanceMotion
tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step36/replay.py \
  --output-name mujoco_step49_r2 \
  --trial balance_bend_1000hz --speed 0.5
```

Inspect actual bending, hold, recovery, feet and rearward sway. A viewer loop
restart is not part of the recorded physics. Do not replay the old failed output
name or attempt replay before completion.

## Return and failure evidence

Return `data/mujoco_step49_r2_return.zip`, the terminal output, and what replay
looked like. This includes the captured-QP qualification, numerical provenance,
original physical checks, and proposed-versus-measured controller traces.

On `STEP49_STOP`, retain the partial output. Send `data/mujoco_step49_r2_setup.log`
and `data/mujoco_step49_r2/failure.json`. A numerical solve failure additionally
writes `rejected_problem.npz` and `optimizer_failure.json` when possible, so
another matrix-capture simulation is not needed. Do not delete old evidence or
rerun historical installers.

## Validation boundary

The exact returned 75-variable problem was solved in the assistant workspace,
and passed the frozen original audit without changing its tolerance. Constructed
problems, independent face enumeration, target perturbations and source/runner
regressions are separate evidence. A SciPy bounded least-squares calculation was
used as an independent workspace comparison only; SciPy is not in this package
and is not needed on codiserver.

The original suite is migrated only at its removed numerical call sites; its
native-solver-failure test now injects failure at the actual SVD/least-squares
boundary. The original file remains unmodified in the preceding package.
No movement, contact or outcome criterion is weakened. A test comparing BLAS
products checks their mathematical equality using a dot-product forward-error
bound rather than assuming cross-platform bitwise equality of floating-point
sums. This does not change any runtime acceptance criterion.

The new closed-loop MuJoCo trials and GUI replay have **not** been run in the
assistant workspace. The pinned engine was unavailable. Codiserver supplies
that physical acceptance result. No successful bend, disturbance recovery,
human impact realism, training readiness, or automatic deployment is claimed.

Primary numerical API references:
https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.lsq_linear.html
https://raw.githubusercontent.com/google-deepmind/mujoco/3.14.0/src/engine/engine_util_solve.c
