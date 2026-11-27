#!/usr/bin/env python3
"""Reproduce only Step49's short candidate prefix and retain the rejected QP.

No installer, source edits, baseline simulation, alternate controller, tolerance
change or replay. The existing shared runner and policy perform the short repeat.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

sys.dont_write_bytecode = True
from diagnostic_core import (KKT_ERROR, MAX_EARLY_STEPS, WARM_REPEATS, DiagnosticCaptured,
                             CapturePolicy, assess, conditioning, npz_payload,
                             postmortem_solves, problem_digest, require, to_json)
HERE = Path(__file__).resolve().parent
OUTPUT = 'mujoco_step49_optimizer_probe'
OLD = 'mujoco_step49'
OLD_TRIAL = 'balance_bend_1000hz'
LABEL = 'candidate_prefix'
DT = .001


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def strict(raw):
    def pairs(items):
        d={}
        for k,v in items:
            require(k not in d, 'Duplicate JSON key: ' + k); d[k]=v
        return d
    def invalid(value): raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def safe(root: Path, relative: str) -> Path:
    part=Path(relative)
    require(not part.is_absolute() and part.parts and '..' not in part.parts, 'Unsafe relative path')
    require(not root.is_symlink(), 'Symlink root refused')
    p=root
    for item in part.parts:
        p=p/item;require(not p.is_symlink(), 'Symlink refused: ' + str(p))
    p.resolve().relative_to(root.resolve())
    return p


def write_new(path: Path, value) -> None:
    with path.open('x', encoding='utf-8') as f:
        json.dump(to_json(value), f, indent=2, allow_nan=False);f.write('\n')


def verify_package() -> dict:
    raw=safe(HERE,'SHA256SUMS.json').read_bytes();manifest=strict(raw)
    require(manifest['schema']=='dancemotion.optimizer_capture_package.v1','Wrong capture package')
    actual={p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file()
            and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.md','.sh')
            and p.name!='SHA256SUMS.json'}
    require(actual==set(manifest['files']),'Capture package file coverage differs')
    snap={str(HERE/'SHA256SUMS.json'):raw}
    for name,h in manifest['files'].items():
        p=safe(HERE,name);b=p.read_bytes();require(sha(b)==h,'Capture package changed: '+name);snap[str(p)]=b
    return snap


def bind_original(root: Path):
    """Import the installed graph in its established order; no copied runtime."""
    expected=strict(safe(HERE,'original_hashes.json').read_bytes())
    source=safe(root,'tools/mujoco_step49')
    for name,h in expected.items():
        require(sha(safe(source,name).read_bytes())==h,'Original Step49 source changed: '+name)
    for name in ('checkpoint','balance_math','balance_policy','balance_study'):
        prior=sys.modules.get(name)
        require(prior is None or Path(prior.__file__).resolve()==source/(name+'.py'),
                'Foreign imported module: '+name)
    sys.path.insert(0,str(source))
    cp=importlib.import_module('checkpoint')
    checkpoint=cp.load(root,True)
    runtime=cp.bind_runtime(root)
    # The shared binder runs before importing any of its dependent clients.
    bm=importlib.import_module('balance_math')
    bp=importlib.import_module('balance_policy')
    study=importlib.import_module('balance_study')
    return cp,checkpoint,runtime,bm,bp,study


def retained_failure(root: Path, cp, checkpoint, bm) -> tuple[dict,list,dict]:
    snapshot={}
    def read(name):
        path=cp.ordinary(root,'data/'+OLD+'/'+name)
        raw=path.read_bytes();snapshot[str(path)]=raw;return raw
    require(not cp.ordinary(root,'data/'+OLD+'/report.json').exists(),
            'Expected the incomplete Step49 run, not a completed experiment')
    failure=strict(read('failure.json'))
    require(failure.get('status')=='SUPPORT_AWARE_CONTROL_EXECUTION_FAILED' and
            failure.get('error')==KKT_ERROR and failure.get('current_trial')==OLD_TRIAL,
            'This capture is for the reported Step49 candidate KKT rejection')
    require(failure.get('completed_trials')==['old_bend_1000hz','old_bend_2000hz'],
            'Expected both completed old-controller trials')
    plan=strict(read('plan.json'))
    require(plan.get('controller')==bm.PROFILE and plan.get('reference')==checkpoint.lower['plan']['references']['bend_rise'],
            'Original candidate/reference descriptor differs')
    require(read('actuated_model.xml')==checkpoint.xml,'Original failed model differs')
    for label in failure['completed_trials']:
        evaluation=strict(read(label+'_evaluation.json'))
        require(evaluation['label']==label and evaluation['completed'] and evaluation['prefix_reproduction']['passed'],
                'Missing completed baseline reproduction receipt: '+label)
    raw=read(OLD_TRIAL+'.jsonl.gz')
    with gzip.GzipFile(fileobj=__import__('io').BytesIO(raw),mode='rb') as f:
        rows=[]
        for line in f:
            require(len(line)<=2_000_000,'Oversized prefix record')
            rows.append(strict(line))
            require(len(rows)<=MAX_EARLY_STEPS,'Candidate prefix exceeds the one-second diagnostic bound')
    validate_prefix(rows)
    return failure,rows,snapshot


def validate_prefix(rows):
    require(1<=len(rows)<=MAX_EARLY_STEPS,'Empty or over-budget candidate prefix')
    for i,row in enumerate(rows):
        t=row.get('time_seconds')
        require(isinstance(t,(int,float)) and not isinstance(t,bool) and math.isfinite(t)
                and abs(t-i*DT)<1e-8,'Incomplete candidate prefix clock')
        for field in ('qpos','qvel','ctrl','actuator_force_Nm','com_m','com_velocity_m_s','floor_force_world_N'):
            values=row.get(field)
            require(isinstance(values,list) and values and all(isinstance(v,(int,float)) and not isinstance(v,bool)
                    and math.isfinite(v) for v in values),'Invalid retained prefix field: '+field)
    return len(rows)*DT


def make_bundle(out: Path, bundle: Path) -> None:
    files=[p for p in sorted(out.iterdir()) if p.is_file()]
    manifest={p.name:sha(p.read_bytes()) for p in files}
    write_new(out/'files.json',{'sha256':manifest})
    with ZipFile(bundle,'x',compression=ZIP_DEFLATED) as z:
        for p in files+[out/'files.json']:z.write(p,arcname=p.name)


def run(args):
    rawroot=Path(args.project);require(not rawroot.is_symlink(),'Symlink project refused')
    root=rawroot.resolve();out=safe(root,'data/'+OUTPUT);bundle=safe(root,'data/'+OUTPUT+'_return.zip')
    require(not out.exists() and not bundle.exists(),'Diagnostic outputs exist; keep them instead of overwriting')
    require(HERE.is_relative_to(root),'Extract this capture under the project tools directory')
    snapshot=verify_package()
    print('STEP49_OPTIMIZER_BIND_EXISTING_FAILURE',flush=True)
    cp,checkpoint,r,bm,bp,study=bind_original(root)
    for source in (checkpoint.snapshot,r.snap):
        for k,v in source.items():
            require(k not in snapshot or snapshot[k]==v,'Conflicting source snapshot');snapshot[k]=v
    failure,rows,old_snapshot=retained_failure(root,cp,checkpoint,bm);snapshot.update(old_snapshot)
    horizon=validate_prefix(rows);expected_step=len(rows)
    print(f'STEP49_OPTIMIZER_PREFIX states={len(rows)} rejected_index={expected_step} '
          f'bounded_simulation_end={horizon:.6g}s old_baselines_rerun=False',flush=True)
    cp.unchanged(snapshot);out.mkdir()
    captured=False
    try:
        write_new(out/'plan.json',{
            'schema':'dancemotion.optimizer_rejection_capture.v1','original_output':OLD,
            'original_trial':OLD_TRIAL,'original_failure':failure,
            'maximum_integration_steps':expected_step,'timestep_s':DT,'short_observation_horizon_s':horizon,
            'original_reference_horizon_s':12.,'unchanged_profile':bm.PROFILE,
            'baselines_rerun':False,'source_files_replaced':[],
            'original_policy_and_runner_unchanged':True,'no_rejected_commands_applied':True,
            'postmortem_solver_call_budget':1+WARM_REPEATS,
            'postmortem_results_never_return_to_live_simulation':True})
        write_new(out/'original_failure.json',failure)
        with (out/'actuated_model.xml').open('xb') as f:f.write(checkpoint.xml)
        import mujoco as mj
        r.exp.check_version(mj,r.bridge)
        base=mj.MjModel.from_xml_string(r.base_xml)
        model=mj.MjModel.from_xml_string(checkpoint.xml.decode());model.opt.timestep=DT
        mapping=r.ground.bind_physical(mj,base,r.rig,r.profile,r.geoms,r.bridge)
        channels=r.control.channels_for(r.profile)
        bindings,free=r.exp.bind_actuators(mj,np,model,base,r.rig,r.profile,mapping,channels)
        require(channels==checkpoint.prior['controller_channels'],'Motor configuration changed')
        initial=copy.deepcopy(r.clip['frames'][0]['people'][0]);initial['id']='physics_dancer_001'
        initial['root_position'][:2]=[0.,0.]
        initial['root_position'][2]+=.001-r.pp.proxy_minimum_z(r.geoms,*r.rig.forward(initial['local_rotations'],initial['root_position']))
        reference=r.lr.bind(r.rig,r.profile,mapping,r.pp,model.nq,initial)
        original=next(t for t in checkpoint.lower['trials'] if t['label']=='bend_rise_1000hz')
        require(reference.specification()==original['reference'],'Bound reference differs')
        shift=checkpoint.prior['plan']['scratch_only_root_translation_z_m']
        prefix=r.fm.PrefixCheck(rows,DT,rows[-1]['time_seconds'])
        floor=int(mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,'floor'))
        from contextlib import ExitStack
        with ExitStack() as stack:
            obsraw=stack.enter_context((out/(LABEL+'_observations.jsonl.gz')).open('xb'))
            obsw=stack.enter_context(gzip.GzipFile(fileobj=obsraw,mode='wb',filename='',mtime=0))
            ctlraw=stack.enter_context((out/(LABEL+'_controller.jsonl.gz')).open('xb'))
            ctlw=stack.enter_context(gzip.GzipFile(fileobj=ctlraw,mode='wb',filename='',mtime=0))
            ctl=bp.BalancePolicy(mj,model,mapping,r.rig,reference,bindings,free,r.sp.derivatives,shift,ctlw)
            wrapper=CapturePolicy(ctl,bm,expected_step,prefix)
            contact=r.observer.ContactObserver(mj,np,model,floor,checkpoint.policy['enabled_pairs'])
            fall=r.fo.FallObserver(contact,mj,np,mapping,r.rig.root,reference,prefix,r.control.CRITERIA,initial['root_position'][2],obsw)
            observer=study.ObservedPolicy(fall,ctl)
            try:
                r.exp.run_trial(mj,np,model,mapping,r.rig,r.profile,r.pp,r.ground,r.bridge,
                                bindings,free,initial,reference,LABEL,horizon,True,out,
                                check_fall=False,contact_observer=observer,control_policy=wrapper)
            except DiagnosticCaptured:
                captured=True
        cp.unchanged(snapshot)
        if not captured:
            write_new(out/'report.json',{'status':'OPTIMIZER_REJECTION_NOT_REPRODUCED',
                'prefix_reproduction':prefix.report(),'integration_steps':expected_step,
                'meaning':'The original rejection did not recur at its expected step. No controller qualification or repair is claimed.',
                'inputs_unchanged':True})
            make_bundle(out,bundle)
            print('OPTIMIZER_REJECTION_NOT_REPRODUCED',flush=True)
            print('Return package:',bundle,flush=True)
            return
        p,z,state,extras,info=wrapper.captured
        payload=npz_payload(p,z,state,extras)
        with (out/'rejected_problem.npz').open('xb') as f:np.savez_compressed(f,**payload)
        write_new(out/'captured_state.json',info)
        # This analysis starts only after run_trial has unwound and closed streams.
        result=assess(bm,p,z);matrix=conditioning(p)
        post,vectors=postmortem_solves(mj,bm,p,z)
        with (out/'postmortem_vectors.npz').open('xb') as f:np.savez_compressed(f,**vectors)
        cp.unchanged(snapshot)
        worst=result['worst_variable']['index']
        identity=({'kind':'motor','binding':bindings[worst]} if worst<len(bindings)
                  else {'kind':'contact_ray','contact_index':(worst-len(bindings))//4,
                        'ray_index':(worst-len(bindings))%4})
        report={'schema':'dancemotion.optimizer_rejection_capture.v1','status':'OPTIMIZER_REJECTION_CAPTURED',
                'original_error':KKT_ERROR,'rejection':info,'original_result':result,
                'worst_variable_identity':identity,'conditioning':matrix,
                'problem_digest':problem_digest(p),'problem_file':'rejected_problem.npz',
                'problem_sha256':sha((out/'rejected_problem.npz').read_bytes()),
                'task_descriptors':[{'name':name,'jacobian_key':f'task_{i:02d}_J','target_key':f'task_{i:02d}_target'}
                                    for i,(name,_,_) in enumerate(p['tasks'])],
                'prefix_reproduction':prefix.report(),'postmortem_same_problem_resolves':post,
                'postmortem_vector_file':'postmortem_vectors.npz',
                'postmortem_solver_calls':len(post),'postmortem_simulation_steps':0,
                'simulation_integration_steps':expected_step,'original_candidate_unchanged':True,
                'source_files_replaced':[],'candidate_bend_qualification':'NOT_ESTABLISHED_EXECUTION_STOP',
                'postmortem_solution_applied_to_body':False,'inputs_unchanged':True,
                'environment':{'python':sys.version,'numpy':np.__version__,'mujoco':mj.__version__,
                               'engine':mj.mj_versionString(),'platform':platform.platform()},
                'input_sha256':{str(Path(k).relative_to(root)):sha(v) for k,v in snapshot.items()},
                'limitations':['Diagnostic reproduction of one rejected optimizer call, not a controller repair or new physical outcome.',
                               'A successful same-problem warm-start solve is numerical evidence only; it is never applied to live controls.',
                               'The native nonnegative return is a free-subspace rank, not an independent convergence certificate.',
                               'Extended precision is analysis only and can match float64 on some platforms.']}
        write_new(out/'report.json',report);make_bundle(out,bundle)
        print('OPTIMIZER_REJECTION_CAPTURED',flush=True)
        print('Rejected time:',format(info['time_seconds'],'.17g'),'s | variables:',len(z),
              '| contacts:',len(info['available_contacts']),flush=True)
        print('KKT residual:',format(result['normalized_kkt_residual_recomputed'],'.12g'),
              '| unchanged limit:',bm.PROFILE['normalized_kkt_tolerance'],flush=True)
        print('Postmortem accepted solves:',[v['name'] for v in post if v['accepted_by_unchanged_check'] and not v['native_rank_failed']],flush=True)
        print('No rejected or postmortem command was applied. No controller repair claimed.',flush=True)
        print('Return package:',bundle,flush=True)
    except BaseException as exc:
        try:
            write_new(out/'failure.json',{'status':'OPTIMIZER_CAPTURE_EXECUTION_FAILED','error_type':type(exc).__name__,
                'error':str(exc),'original_rejection_captured':captured,'partial_outputs_preserved':True})
        except Exception:pass
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    args=p.parse_args()
    try:run(args)
    except Exception as exc:
        print('STEP49_OPTIMIZER_CAPTURE_STOP:',exc,flush=True);traceback.print_exc();raise SystemExit(1)


if __name__=='__main__':main()
