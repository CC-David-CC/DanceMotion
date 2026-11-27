#!/usr/bin/env python3
"""Real captured-matrix regression and constructed numerical tests; no physics."""
from __future__ import annotations
import ast,copy,hashlib,importlib.util,itertools,json,sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bounded_lsq import solve_box_lsq,NumericalFailure
import balance_math as bm

HERE=Path(__file__).resolve().parent
FIXTURE_SHA='d3cb80802fd1687fa64ddb475e41beabde13aa2dbe09c2fdf294f7382abc186c'
ORIGINAL_SHA='89b68255434129f9495ad472f096bf868621c25fbaa1796dc16c3d87d9d35430'


def original():
    path=HERE/'fixtures/original_balance_math.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ORIGINAL_SHA:raise ValueError('Original audit fixture changed')
    spec=importlib.util.spec_from_file_location('original_math_oracle',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def capture():
    path=HERE/'fixtures/rejected_problem.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=FIXTURE_SHA:raise ValueError('Captured problem changed')
    with np.load(path,allow_pickle=False) as z:
        p={k:z[k].copy() for k in z.files}
    p['tasks']=[(name,p[f'task_{i:02d}_J'],p[f'task_{i:02d}_target'])
                for i,name in enumerate(('posture','root_attitude','com','contact'))]
    return p


def build(A,y,motors):
    A=np.asarray(A,dtype=float);return bm.problem(A,np.zeros(A.shape[0]),[('test',np.eye(A.shape[0]),np.asarray(y),1.,1.)],motors,A.shape[1]-motors)


def tiny_oracle(p):
    """Enumerate every face of small boxes; test-only independent normal solve."""
    n=len(p['g']);best=None
    for states in itertools.product((-1,0,1),repeat=n):
        x=np.zeros(n);free=np.flatnonzero(np.asarray(states)==0);fixed=np.flatnonzero(np.asarray(states)!=0)
        for j in fixed:x[j]=p['lower'][j] if states[j]<0 else p['upper'][j]
        if len(free):x[free]=np.linalg.solve(p['H'][np.ix_(free,free)],-p['g'][free]-p['H'][np.ix_(free,fixed)]@x[fixed])
        if np.any(x<p['lower']-1e-10) or np.any(x>p['upper']+1e-10):continue
        value=float(.5*x@p['H']@x+p['g']@x)
        if best is None or value<best[0]:best=(value,x)
    assert best is not None
    return best[1]


class CaptureTests(unittest.TestCase):
    def test_captured_payload_hash_and_no_pickle(self):
        p=capture();self.assertEqual(p['A'].shape,(71,75));self.assertEqual(p['B'].shape,(41,75))
    def test_rejected_result_still_rejected(self):
        p=capture()
        for m in (bm,original()):
            with self.assertRaisesRegex(ValueError,'KKT'):m.check_solution(p,p['rejected_z'])
    def test_real_captured_problem_passes_original_audit(self):
        p=capture();x,a,audit=bm.solve_bounded(p)
        _,oldacc,old=original().check_solution(p,x/p['scale'])
        self.assertLess(old['normalized_kkt_residual'],2e-6)
        self.assertLess(audit['normalized_kkt_residual'],1e-9)
        self.assertTrue(np.array_equal(a,oldacc))
    def test_capture_objective_and_profile_unchanged(self):
        p=capture();o=original();self.assertEqual(bm.PROFILE,o.PROFILE)
        # Different BLAS builds may sum products in a different order.
        # Validate the same mathematical objective with a dot-product forward
        # error bound, not an impossible cross-platform bitwise identity.
        A,y=p['A'],p['y'];eps=np.finfo(float).eps;m=len(y)
        gamma=m*eps/(1-m*eps)
        Hb=2*gamma*(np.abs(A).T@np.abs(A))+2*eps*.001*np.eye(75)
        gb=2*gamma*(np.abs(A).T@np.abs(y))
        self.assertTrue(np.all(np.abs(p['H']-(A.T@A+.001*np.eye(75)))<=Hb))
        self.assertTrue(np.all(np.abs(p['g']+A.T@y)<=gb))
    def test_capture_solution_is_better_not_audit_relaxation(self):
        p=capture();x,_,a=bm.solve_bounded(p);oldx=p['scale']*p['rejected_z']
        oldobj=.5*oldx@p['H']@oldx+p['g']@oldx
        self.assertLess(a['objective'],oldobj-9000)
        self.assertEqual(bm.PROFILE['normalized_kkt_tolerance'],2e-6)
    def test_capture_no_proposal_outside_bounds(self):
        p=capture();x,_,_=bm.solve_bounded(p)
        self.assertTrue(np.all(x>=p['lower']-1e-15));self.assertTrue(np.all(x<=p['upper']+1e-15))
        self.assertTrue(np.all(x[35:]>=0))
    def test_capture_acceleration_map_and_equation_limit_unchanged(self):
        p=capture();x,a,_=bm.solve_bounded(p)
        # Check the captured affine acceleration mapping. The native M-based
        # force-equation audit still runs separately in the physical policy.
        self.assertTrue(np.allclose(a,p['B']@x+p['bias_acc'],rtol=0,atol=1e-13))
        self.assertEqual(bm.PROFILE['equation_residual_tolerance_N_or_Nm'],2e-6)
    def test_capture_repeat_is_deterministic(self):
        p=capture();a=bm.solve_bounded(p);b=bm.solve_bounded(p)
        self.assertTrue(np.array_equal(a[0],b[0]));self.assertEqual(a[2],b[2])
    def test_capture_inputs_not_mutated(self):
        p=capture();before={k:v.copy() for k,v in p.items() if isinstance(v,np.ndarray)}
        bm.solve_bounded(p)
        for k,v in before.items():self.assertTrue(np.array_equal(v,p[k]),k)
    def test_capture_wrong_solution_not_repaired_by_audit(self):
        p=capture();z=p['rejected_z'].copy()
        with self.assertRaises(ValueError):bm.check_solution(p,z)
        self.assertTrue(np.array_equal(z,p['rejected_z']))
    def test_captured_target_perturbations(self):
        base=capture();rng=np.random.default_rng(4319)
        for i in range(20):
            p=build(base['A'],base['y']+rng.normal(0,.05,len(base['y'])),35)
            x,_,_=bm.solve_bounded(p)
            self.assertLess(original().check_solution(p,x/p['scale'])[2]['normalized_kkt_residual'],2e-6)


class NumericalTests(unittest.TestCase):
    def test_known_interior(self):
        p=build(np.eye(3),[.2,-.3,.4],2);x,_,_=bm.solve_bounded(p);np.testing.assert_allclose(x,np.array([.2,-.3,.4])/1.001,atol=1e-12)
    def test_bound_solution(self):
        p=build(np.eye(3),[2,-2,-2],2);x,_,_=bm.solve_bounded(p);np.testing.assert_allclose(x,[1,-1,0],atol=1e-14)
    def test_bound_solution_is_reoptimized_not_final_clipping(self):
        p=build([[1,2],[0,1]],[3,-1],2);x,_,_=bm.solve_bounded(p)
        np.testing.assert_allclose(x,tiny_oracle(p),atol=1e-10)
    def test_random_small_problems_against_face_enumeration(self):
        rng=np.random.default_rng(9421)
        for n in range(1,6):
            for _ in range(20):
                p=build(rng.normal(size=(n+3,n)),rng.normal(size=n+3)*6,max(1,n//2))
                x,_,_=bm.solve_bounded(p);expected=tiny_oracle(p)
                np.testing.assert_allclose(x,expected,rtol=0,atol=2e-6)
    def test_redundant_columns_with_original_regularizer(self):
        p=build([[1,1,1,1],[2,2,2,2]],[1,2],2);x,_,a=bm.solve_bounded(p)
        self.assertLess(a['normalized_kkt_residual'],2e-6);self.assertTrue(np.all(x>=p['lower']))
    def test_conditioned_multiscale_problem(self):
        p=build([[1e5,1e5,0],[0,1e-3,2]],[2e4,.4],2);x,_,a=bm.solve_bounded(p)
        self.assertLess(a['normalized_kkt_residual'],2e-6)
    def test_no_contact_has_no_root_force(self):
        B=np.zeros((7,1));B[6,0]=1;b=np.zeros(7);b[2]=-9.81
        p=bm.problem(B,b,[('height',np.eye(7)[[2]],[0.],1,1)],1,0)
        _,a,_=bm.solve_bounded(p);self.assertEqual(a[2],-9.81)
    def test_variable_permutation(self):
        p=capture();C=np.vstack([p['A'],np.sqrt(.001)*np.eye(75)]);d=np.r_[p['y'],np.zeros(75)]
        perm=np.random.default_rng(42).permutation(75)
        v,_=solve_box_lsq(C[:,perm],d,p['lower'][perm],p['upper'][perm],p['scale'][perm],1+np.max(np.abs(p['solver_g'])))
        x=np.empty(75);x[perm]=v
        self.assertLess(bm.check_solution(p,x/p['scale'])[2]['normalized_kkt_residual'],2e-6)
        self.assertLess(np.max(np.abs(x-bm.solve_bounded(p)[0])),1e-7)
    def test_row_permutation(self):
        p=capture();C=np.vstack([p['A'],np.sqrt(.001)*np.eye(75)]);d=np.r_[p['y'],np.zeros(75)]
        perm=np.random.default_rng(3).permutation(len(d))
        x,_=solve_box_lsq(C[perm],d[perm],p['lower'],p['upper'],p['scale'],1+np.max(np.abs(p['solver_g'])))
        self.assertLess(bm.check_solution(p,x/p['scale'])[2]['normalized_kkt_residual'],2e-6)
    def test_outside_result_cannot_pass(self):
        p=build(np.eye(2),[0,0],1)
        with self.assertRaisesRegex(ValueError,'bound'):bm.check_solution(p,p['solver_upper']+1)
    def test_rank_loss_stops(self):
        with self.assertRaisesRegex(NumericalFailure,'rank'):solve_box_lsq(np.ones((2,2)),[1,1],[-1,-1],[1,1],[1,1],1)
    def test_fixed_work_budget_stops(self):
        with self.assertRaisesRegex(NumericalFailure,'budget'):solve_box_lsq(np.eye(2),[1,1],[-1,-1],[1,1],[1,1],1,max_solves=1)
    def test_svd_failure_is_not_fallback(self):
        with patch('numpy.linalg.lstsq',side_effect=np.linalg.LinAlgError('test failure')):
            with self.assertRaisesRegex(NumericalFailure,'factorization'):bm.solve_bounded(build(np.eye(1),[0],1))
    def test_error_diagnostics_own_their_arrays(self):
        p=build(np.eye(1),[0],1)
        with patch('balance_math.solve_box_lsq',side_effect=NumericalFailure('stop')):
            try:bm.solve_bounded(p)
            except NumericalFailure as e:saved=e
        saved.arrays['A'][:]=8;self.assertEqual(p['A'][0,0],1)
    def test_error_preserves_unmodified_input(self):
        p=build(np.eye(1),[0],1);a=p['A'].copy()
        with patch('balance_math.solve_box_lsq',side_effect=NumericalFailure('stop')):
            with self.assertRaises(NumericalFailure):bm.solve_bounded(p)
        self.assertTrue(np.array_equal(a,p['A']))
    def test_bad_shape_rejected(self):
        with self.assertRaises(NumericalFailure):solve_box_lsq(np.eye(2),[0],[-1,-1],[1,1],[1,1],1)
    def test_nonfinite_rejected(self):
        for value in (np.inf,np.nan):
            with self.assertRaises(NumericalFailure):solve_box_lsq([[value]],[0],[-1],[1],[1],1)
    def test_bad_bounds_rejected(self):
        for lo,hi in (([1],[1]),([2],[1])):
            with self.assertRaises(NumericalFailure):solve_box_lsq([[1]],[0],lo,hi,[1],1)
    def test_bad_scale_rejected(self):
        with self.assertRaises(NumericalFailure):solve_box_lsq([[1]],[0],[-1],[1],[0],1)
    def test_bad_tolerance_rejected(self):
        with self.assertRaises(NumericalFailure):solve_box_lsq([[1]],[0],[-1],[1],[1],1,tolerance=0)
    def test_bad_budget_rejected(self):
        with self.assertRaises(NumericalFailure):solve_box_lsq([[1]],[0],[-1],[1],[1],1,max_solves=True)
    def test_positive_at_lower_is_valid(self):
        p=build([[1]],[-2],1);x,_,_=bm.solve_bounded(p);self.assertEqual(x[0],-1.)
    def test_negative_at_upper_is_valid(self):
        p=build([[1]],[2],1);x,_,_=bm.solve_bounded(p);self.assertEqual(x[0],1.)
    def test_wrong_bound_sign_rejected(self):
        p=build([[1]],[.2],1)
        for z in (p['solver_lower'],p['solver_upper']):
            with self.assertRaisesRegex(ValueError,'KKT'):bm.check_solution(p,z)
    def test_zero_residual_regularization_not_removed(self):
        p=build(np.eye(2),[.2,.3],1);x,_,_=bm.solve_bounded(p)
        np.testing.assert_allclose(x,[.2/1.001,.3/1.001],atol=1e-12)
    def test_original_checker_source_unchanged(self):
        def code(path,name):
            return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name))
        for name in ('check_solution','problem','actuator_commands','motor_matrix','rays','add_feedback'):
            self.assertEqual(code(HERE/'balance_math.py',name),code(HERE/'fixtures/original_balance_math.py',name))
    def test_no_native_or_alternate_solver_called(self):
        text=(HERE/'bounded_lsq.py').read_text();self.assertNotIn('mju_boxQP',text);self.assertNotIn('scipy',text)
        calls=[ast.unparse(n.func) for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call)]
        self.assertIn('np.linalg.lstsq',calls);self.assertNotIn('np.linalg.solve',calls)
    def test_solver_does_not_integrate_or_write_files(self):
        calls=[ast.unparse(n.func) for n in ast.walk(ast.parse((HERE/'bounded_lsq.py').read_text())) if isinstance(n,ast.Call)]
        self.assertFalse(any(x.endswith(('.mj_step','.mj_step1','.mj_step2','.write_text','.write_bytes','.open')) for x in calls))


def regression_record():
    p=capture();x,acc,audit=bm.solve_bounded(p);_,_,old=original().check_solution(p,x/p['scale'])
    C=np.vstack([p['A'],np.sqrt(.001)*np.eye(75)])
    return {'schema':'dancemotion.captured_problem_numerical_regression.v1','captured_problem_sha256':FIXTURE_SHA,
      'original_audit_source_sha256':ORIGINAL_SHA,'captured_time_s':float(p['state_time_seconds']),
      'variables':75,'original_checker_passed':True,'unchanged_tolerance':bm.PROFILE['normalized_kkt_tolerance'],
      'audit':audit,'original_checker_audit':old,'square_root_condition_number':float(np.linalg.cond(C)),
      'normal_equation_condition_number':float(np.linalg.cond(p['H'])),
      'scaled_normal_equation_condition_number':float(np.linalg.cond(p['solver_H'])),
      'solution_x':x.tolist(),'predicted_acceleration':acc.tolist(),
      'physics_steps':0,'controller_motion_qualified':False}

if __name__=='__main__':
    print('Real captured optimizer problem plus constructed algebra; no new physics.',flush=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if result.wasSuccessful():
        r=regression_record();print('CAPTURED_QP_REPAIR_VERIFIED residual='+str(r['audit']['normalized_kkt_residual']),flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
