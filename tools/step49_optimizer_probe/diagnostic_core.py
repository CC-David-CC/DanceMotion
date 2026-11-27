"""Read-only diagnostics for an already rejected Step49 quadratic program.

Nothing in this module selects or applies a replacement motor command. Native
re-solves are postmortem calculations on private copies after the live trial
has stopped. The original objective, box bounds and acceptance check stay intact.
"""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
from typing import Any
import numpy as np

KKT_ERROR = 'Optimizer KKT residual exceeds declared tolerance'
MAX_EARLY_STEPS = 1000
WARM_REPEATS = 4


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def to_json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return to_json(value.tolist())
    if isinstance(value, np.generic):
        return to_json(value.item())
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, float):
        require(math.isfinite(value), 'Nonfinite JSON diagnostic')
    require(value is None or isinstance(value, (str, bool, int, float)),
            'Unsupported diagnostic type: ' + type(value).__name__)
    return value


def numeric(value: Any, shape: tuple[int, ...] | None = None) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    require(shape is None or a.shape == shape, 'Diagnostic array shape mismatch')
    require(bool(np.all(np.isfinite(a))), 'Nonfinite diagnostic array')
    return a


def projected_gradient(H, g, z, lo, hi):
    """Recompute the ORIGINAL check, including its unchanged boundary tolerance."""
    z = numeric(z); n = z.size
    H = numeric(H, (n, n)); g = numeric(g, (n,))
    lo = numeric(lo, (n,)); hi = numeric(hi, (n,))
    require(bool(np.all(lo < hi)), 'Invalid box in captured problem')
    gradient = H @ z + g
    residual = gradient.copy()
    residual[(z <= lo + 1e-7) & (gradient >= 0)] = 0
    residual[(z >= hi - 1e-7) & (gradient <= 0)] = 0
    relative = float(np.max(np.abs(residual)) / (1 + np.max(np.abs(g))))
    return gradient, residual, relative


def assess(bm, p: dict, z: np.ndarray) -> dict:
    """Two independent residual calculations plus the untouched actual audit."""
    z = numeric(z, (len(p['g']),))
    H, g, lo, hi = (p[k] for k in ('solver_H', 'solver_g', 'solver_lower', 'solver_upper'))
    grad, residual, ratio = projected_gradient(H, g, z, lo, hi)
    worst = int(np.argmax(np.abs(residual)))
    # Extended-precision arithmetic is a diagnostic only, not an acceptance path.
    ld = np.longdouble
    Hld, gld, zld = (np.asarray(x, dtype=ld) for x in (H, g, z))
    grad_ld = Hld @ zld + gld
    rld = grad_ld.copy()
    rld[(zld <= np.asarray(lo, dtype=ld) + ld('1e-7')) & (grad_ld >= 0)] = 0
    rld[(zld >= np.asarray(hi, dtype=ld) - ld('1e-7')) & (grad_ld <= 0)] = 0
    ratio_ld = float(np.max(np.abs(rld)) / (1 + np.max(np.abs(gld))))
    try:
        _, _, original = bm.check_solution(p, z.copy())
        accepted, error = True, None
    except ValueError as exc:
        original = None
        accepted, error = False, str(exc)
    x = numeric(p['scale']) * z
    lower_violation = float(max(0., np.max(lo - z)))
    upper_violation = float(max(0., np.max(z - hi)))
    return {
        'accepted_by_unchanged_check': accepted,
        'original_check_error': error,
        'original_audit': original,
        'normalized_kkt_residual_recomputed': ratio,
        'unchanged_normalized_kkt_limit': float(bm.PROFILE['normalized_kkt_tolerance']),
        'extended_precision_kkt_residual': ratio_ld,
        'extended_precision_mantissa_bits': int(np.finfo(ld).nmant),
        'max_gradient_float64_vs_extended_difference': float(np.max(np.abs(grad_ld - grad))),
        'solver_lower_bound_violation_max': lower_violation,
        'solver_upper_bound_violation_max': upper_violation,
        'unscaled_lower_bound_violation_max': float(max(0., np.max(p['lower'] - x))),
        'unscaled_upper_bound_violation_max': float(max(0., np.max(x - p['upper']))),
        'objective_without_constant': float(.5 * z @ H @ z + g @ z),
        'worst_variable': {'index': worst, 'z': float(z[worst]),
                           'unscaled_x': float(x[worst]),
                           'gradient': float(grad[worst]), 'residual': float(residual[worst]),
                           'lower': float(lo[worst]), 'upper': float(hi[worst])},
    }


def copy_problem(p: dict) -> dict:
    keys = ('H','g','solver_H','solver_g','scale','lower','upper',
            'solver_lower','solver_upper','B','bias_acc','A','y')
    q = {k: numeric(p[k]).copy() for k in keys}
    q['tasks'] = [(str(name), numeric(J).copy(), numeric(a).copy()) for name,J,a in p['tasks']]
    return q


def problem_digest(p: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(k for k in p if k != 'tasks'):
        a = np.ascontiguousarray(p[key])
        h.update(key.encode()); h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes())
    for name,J,a in p['tasks']:
        h.update(name.encode()); h.update(np.asarray(J).tobytes()); h.update(np.asarray(a).tobytes())
    return h.hexdigest()


def traceback_problem(exc: BaseException, bm) -> tuple[dict, np.ndarray, dict]:
    """Read original stack locals AFTER the exception; do not wrap the solver."""
    require(isinstance(exc, ValueError) and str(exc) == KKT_ERROR, 'Not the reported KKT rejection')
    solve = audit = None
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is bm.solve_native.__code__:
            require(solve is None, 'Duplicate solver frame')
            solve = tb.tb_frame.f_locals
        if tb.tb_frame.f_code is bm.check_solution.__code__:
            require(audit is None, 'Duplicate audit frame')
            audit = tb.tb_frame.f_locals
        tb = tb.tb_next
    require(solve is not None and audit is not None, 'Original solver/audit traceback is missing')
    require(solve['p'] is audit['p'], 'Solver and audit used different problem objects')
    require(np.array_equal(solve['z'], audit['z']), 'Solver and audit vectors differ')
    p = copy_problem(solve['p']); z = numeric(solve['z']).copy()
    info = {'native_returned_rank': int(solve['rank']),
            'original_local_relative_residual': float(audit['relative']),
            'capture_method': 'Read exception traceback locals from unchanged solve_native/check_solution',
            'original_message': str(exc)}
    require(np.isclose(assess(bm,p,z)['normalized_kkt_residual_recomputed'], info['original_local_relative_residual'],
                       rtol=1e-12, atol=1e-15), 'Independent residual does not match original audit')
    return p, z, info


def conditioning(p: dict) -> dict:
    H = numeric(p['solver_H']); original = numeric(p['H'])
    def spectrum(a):
        sym = (a + a.T) / 2
        eigenvalues = np.linalg.eigvalsh(sym)
        lo, hi = float(eigenvalues[0]), float(eigenvalues[-1])
        return {'minimum_symmetric_eigenvalue': lo, 'maximum_symmetric_eigenvalue': hi,
                'positive_definite_by_eigenvalues': lo > 0,
                'spectral_condition_estimate': hi/lo if lo > 0 else None,
                'maximum_asymmetry': float(np.max(np.abs(a-a.T)))}
    scaled = p['scale']
    return {'variables': len(p['g']), 'unscaled': spectrum(original), 'solver_coordinates': spectrum(H),
            'scale_min': float(np.min(scaled)), 'scale_max': float(np.max(scaled)),
            'scaled_H_reconstruction_error': float(np.max(np.abs(H-original*scaled[:,None]*scaled[None,:]))),
            'scaled_g_reconstruction_error': float(np.max(np.abs(p['solver_g']-p['g']*scaled))),
            'normal_equation_reconstruction_error': float(np.max(np.abs(
                original-(p['A'].T@p['A'] + np.eye(len(scaled))*1e-3))))}


def postmortem_solves(mj, bm, p: dict, rejected: np.ndarray) -> tuple[list[dict], dict]:
    """At most five native calls on copied QPs; NO simulation or motor output.

    A zero-start repetition checks reproducibility. Up to four warm-start calls
    investigate termination/conditioning using the SAME algorithm and objective.
    These results are never sent back to a live policy.
    """
    fingerprint = problem_digest(p)
    results = []; vectors = {}
    starts = [('zero_restart', np.zeros_like(rejected)), ('warm_1', rejected.copy())]
    warm = None
    for name, start in starts:
        private = copy_problem(p); z = start.copy(); n = len(z)
        rank = mj.mju_boxQP(z, np.empty((n,n+7)), None, private['solver_H'], private['solver_g'],
                            private['solver_lower'], private['solver_upper'])
        require(problem_digest(private) == fingerprint, 'Native solver mutated QP inputs')
        require(isinstance(rank,(int,np.integer)), 'Invalid native optimizer return type')
        summary = assess(bm, p, z)
        summary.update(name=name, native_returned_rank=int(rank), native_rank_failed=bool(rank < 0),
                       maximum_difference_from_rejected_vector=float(np.max(np.abs(z-rejected))))
        results.append(summary); vectors[name] = z.copy()
        if name == 'warm_1' and rank >= 0: warm = z.copy()
    for k in range(2, WARM_REPEATS+1):
        if warm is None: break
        private = copy_problem(p); z = warm.copy(); n = len(z)
        rank = mj.mju_boxQP(z, np.empty((n,n+7)), None, private['solver_H'], private['solver_g'],
                            private['solver_lower'], private['solver_upper'])
        require(problem_digest(private) == fingerprint, 'Native solver mutated QP inputs')
        require(isinstance(rank,(int,np.integer)), 'Invalid native optimizer return type')
        name = 'warm_' + str(k)
        summary = assess(bm,p,z)
        summary.update(name=name, native_returned_rank=int(rank), native_rank_failed=bool(rank < 0),
                       maximum_difference_from_rejected_vector=float(np.max(np.abs(z-rejected))))
        results.append(summary); vectors[name] = z.copy()
        warm = z.copy() if rank >= 0 else None
    require(problem_digest(p) == fingerprint, 'Postmortem modified the captured problem')
    return results, vectors


def npz_payload(p: dict, z: np.ndarray, state: dict, extras: dict) -> dict:
    arrays = {k: v.copy() for k,v in p.items() if k != 'tasks'}
    arrays['rejected_z'] = z.copy()
    for i,(_,J,a) in enumerate(p['tasks']):
        arrays[f'task_{i:02d}_J'] = J.copy(); arrays[f'task_{i:02d}_target'] = a.copy()
    for key,value in state.items(): arrays['state_' + key] = np.asarray(value).copy()
    for key,value in extras.items(): arrays[key] = np.asarray(value).copy()
    require(all(a.dtype.kind in 'fiu' for a in arrays.values()), 'NPZ must contain only numeric arrays, never pickles')
    return arrays


class DiagnosticCaptured(RuntimeError):
    """Expected diagnostic termination, never a successful controller outcome."""


class CapturePolicy:
    def __init__(self, policy, bm, expected_step: int, prefix):
        self.policy, self.bm = policy, bm
        self.expected_step, self.prefix = expected_step, prefix
        self.captured = None

    def __call__(self, mj, np_arg, model, data, target, bindings):
        before = {k: np.array(getattr(data,k), copy=True) for k in
                  ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied')}
        clock = float(data.time)
        try:
            return self.policy(mj,np_arg,model,data,target,bindings)
        except ValueError as exc:
            if str(exc) != KKT_ERROR:
                raise
            require(self.policy.calls == self.expected_step, 'KKT rejection occurred at a different integration index')
            require(self.prefix.report()['passed'], 'Candidate prefix did not reproduce before rejection')
            require(float(data.time) == clock and all(np.array_equal(getattr(data,k),v) for k,v in before.items()),
                    'Rejected policy changed physical state, commands or applied forces')
            p,z,info = traceback_problem(exc,self.bm)
            state = {k: np.array(getattr(data,k), copy=True) for k in
                     ('qpos','qvel','ctrl','qacc','qacc_warmstart','qfrc_bias','qfrc_passive',
                      'qfrc_constraint','qfrc_actuator','actuator_force','xpos','xmat','xipos','subtree_com')}
            state['time_seconds'] = np.asarray(clock); state['target_qpos'] = np.array(target, copy=True)
            extra = {}; contact_rows = []
            tb=exc.__traceback__
            while tb is not None:
                if tb.tb_frame.f_code is self.policy.__call__.__func__.__code__:
                    loc=tb.tb_frame.f_locals
                    for key in ('G','h','com_acc','post','root_acc'):
                        if key in loc: extra['policy_' + key] = numeric(loc[key]).copy()
                    contact_rows = to_json(loc.get('contacts', []))
                tb=tb.tb_next
            info.update(integration_index=self.policy.calls, time_seconds=clock,
                        timestep_s=float(model.opt.timestep), motor_count=len(bindings),
                        available_contacts=contact_rows, native_contact_count=int(data.ncon),
                        rejected_call_changed_state_or_commands=False)
            self.captured=(p,z,state,extra,info)
            raise DiagnosticCaptured('Original optimizer rejection captured; no rejected command applied') from exc
