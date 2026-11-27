"""Bounded dense least squares, one feasible active-set path, NumPy only.

Solve 0.5 ||C x - d||^2 under finite box bounds. Free subproblems are
solved directly by SVD (numpy.linalg.lstsq), never via C.T @ C.
The caller supplies a gradient scale for its *unchanged* optimality convention.
No returned vector is clipped after optimization, no fallback solver is used,
and a fixed operation budget or lost numerical rank raises an exception.
"""
from __future__ import annotations
import numpy as np


class NumericalFailure(ValueError):
    """A rejected numerical result, with optional owned diagnostic arrays."""
    def __init__(self, message, *, arrays=None, details=None):
        super().__init__(message)
        self.arrays = {} if arrays is None else {k: np.array(v, copy=True) for k,v in arrays.items()}
        self.details = {} if details is None else dict(details)


def solve_box_lsq(C, d, lower, upper, gradient_scale, gradient_normalizer,
                  *, tolerance=2e-8, max_solves=None):
    """Return (x, audit); success requires bounded-variable KKT conditions.

    Feasible iterates move toward each free-set least-squares minimizer only
    as far as the next bound. A bound with a wrong-sign multiplier is released.
    Bound assignments are active constraints of the optimization, not a final
    clipping of independently computed motor commands. Full-column-rank C is
    required; the controller supplies its original positive regularizer.
    """
    C=np.array(C,dtype=float,copy=True); d=np.array(d,dtype=float,copy=True)
    lower=np.array(lower,dtype=float,copy=True);upper=np.array(upper,dtype=float,copy=True)
    gs=np.array(gradient_scale,dtype=float,copy=True)
    if C.ndim!=2 or C.shape[1]==0:
        raise NumericalFailure('Least-squares matrix must have nonzero columns')
    m,n=C.shape
    if d.shape!=(m,) or any(v.shape!=(n,) for v in (lower,upper,gs)):
        raise NumericalFailure('Least-squares shapes differ')
    if not all(np.all(np.isfinite(v)) for v in (C,d,lower,upper,gs)):
        raise NumericalFailure('Nonfinite least-squares inputs')
    if np.any(lower>=upper) or np.any(gs<=0):
        raise NumericalFailure('Invalid strict bounds or gradient scaling')
    if not np.isfinite(gradient_normalizer) or gradient_normalizer<=0 or not np.isfinite(tolerance) or tolerance<=0:
        raise NumericalFailure('Invalid optimality normalization/tolerance')
    budget=8*n+32 if max_solves is None else max_solves
    if isinstance(budget,bool) or not isinstance(budget,(int,np.integer)) or budget<1:
        raise NumericalFailure('Invalid free-solve budget')
    solves=0;bound_hits=0;releases=0
    smallest_ratio=1.0
    def free_solve(fixed,x):
        nonlocal solves,smallest_ratio
        if solves>=budget:
            raise NumericalFailure('Bounded least-squares operation budget exhausted',
                 arrays={'last_x':x},details={'free_solves':solves,'budget':int(budget)})
        free=np.flatnonzero(fixed==0);selected=np.flatnonzero(fixed!=0)
        if not len(free):return x.copy()
        rhs=d-C[:,selected]@x[selected]
        a=C[:,free]
        try:
            v,_,rank,s=np.linalg.lstsq(a,rhs,rcond=None)
        except np.linalg.LinAlgError as exc:
            raise NumericalFailure('Free least-squares factorization failed',arrays={'last_x':x}) from exc
        solves+=1
        if rank!=len(free) or not np.all(np.isfinite(v)):
            raise NumericalFailure('Free least-squares system lost numerical rank',
                  arrays={'last_x':x},details={'rank':int(rank),'free_columns':len(free)})
        smallest_ratio=min(smallest_ratio,float(s[-1]/s[0]))
        trial=x.copy();trial[free]=v
        return trial
    # Obtain one unconstrained solution, then enter a feasible active set.
    fixed=np.zeros(n,dtype=np.int8);x=np.zeros(n)
    x=free_solve(fixed,x)
    below=x<=lower;above=x>=upper
    x[below]=lower[below];fixed[below]=-1
    x[above]=upper[above];fixed[above]=1
    while True:
        # Minimize over current free variables while respecting the active bounds.
        while True:
            trial=free_solve(fixed,x)
            badlow=(fixed==0)&(trial<lower)
            badhigh=(fixed==0)&(trial>upper)
            if not np.any(badlow|badhigh):
                x=trial
                # Exact-bound free variables are part of the active set too.
                fixed[(fixed==0)&(x==lower)]=-1
                fixed[(fixed==0)&(x==upper)]=1
                break
            ratios=np.full(n,np.inf)
            ratios[badlow]=(lower[badlow]-x[badlow])/(trial[badlow]-x[badlow])
            ratios[badhigh]=(upper[badhigh]-x[badhigh])/(trial[badhigh]-x[badhigh])
            hit=int(np.argmin(ratios));alpha=float(ratios[hit])
            if not np.isfinite(alpha) or alpha<0 or alpha>1:
                raise NumericalFailure('Invalid bound-intersection step',arrays={'last_x':x})
            x=x+alpha*(trial-x)
            # All truly simultaneous blockers have the same computed step.
            hits=np.flatnonzero(ratios==alpha)
            for j in hits:
                fixed[j]=-1 if badlow[j] else 1
                x[j]=lower[j] if fixed[j]<0 else upper[j]
            bound_hits+=len(hits)
            # The line is feasible in exact arithmetic; refuse significant drift.
            eps=32*np.finfo(float).eps*(1+np.maximum(np.abs(lower),np.abs(upper)))
            if np.any(x<lower-eps) or np.any(x>upper+eps):
                raise NumericalFailure('Feasible active-set step escaped its bounds',arrays={'last_x':x})
            # Roundoff at an intersected face is assigned to that exact constraint.
            # These assignments occur INSIDE the active-set algorithm.
            low=x<lower;high=x>upper
            x[low]=lower[low];fixed[low]=-1
            x[high]=upper[high];fixed[high]=1
        grad=C.T@(C@x-d)
        scaled=gs*grad
        residual=scaled.copy()
        residual[(fixed==-1)&(grad>=0)]=0
        residual[(fixed==1)&(grad<=0)]=0
        metric=float(np.max(np.abs(residual))/gradient_normalizer)
        if not np.isfinite(metric):
            raise NumericalFailure('Nonfinite factored optimality residual',arrays={'last_x':x})
        if metric<=tolerance:
            if np.any(x<lower) or np.any(x>upper):
                raise NumericalFailure('Final solution is outside its exact bounds',arrays={'last_x':x})
            return x,{'method':'bounded_least_squares_svd_active_set.v1',
               'factored_normalized_kkt_residual':metric,'free_solves':solves,
               'free_solve_budget':int(budget),'bound_hits':bound_hits,'bound_releases':releases,
               'free_variable_count':int(np.sum(fixed==0)),
               'minimum_free_singular_value_ratio':smallest_ratio,
               'residual_objective':float(.5*np.linalg.norm(C@x-d)**2)}
        violation=np.zeros(n)
        violation[fixed==-1]=np.maximum(0,-scaled[fixed==-1])
        violation[fixed==1]=np.maximum(0,scaled[fixed==1])
        # If the free minimizer itself is inaccurate, do not fake convergence.
        if np.max(violation)/gradient_normalizer<=tolerance:
            raise NumericalFailure('Free least-squares optimum failed stationarity',arrays={'last_x':x},
                                    details={'factored_normalized_kkt_residual':metric})
        fixed[int(np.argmax(violation))]=0
        releases+=1
