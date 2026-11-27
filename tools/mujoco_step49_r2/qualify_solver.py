"""Release gate: solve the retained 75-variable rejection without a physics step."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from balance_math import solve_bounded,check_solution,PROFILE,SOLVER,require

CAPTURE_SHA='d3cb80802fd1687fa64ddb475e41beabde13aa2dbe09c2fdf294f7382abc186c'

def qualify():
    path=Path(__file__).resolve().parent/'fixtures/rejected_problem.npz'
    raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==CAPTURE_SHA,'Captured regression fixture changed')
    with np.load(path,allow_pickle=False) as z:p={k:z[k].copy() for k in z.files}
    p['tasks']=[(name,p[f'task_{i:02d}_J'],p[f'task_{i:02d}_target'])
               for i,name in enumerate(('posture','root_attitude','com','contact'))]
    before={k:v.copy() for k,v in p.items() if isinstance(v,np.ndarray)}
    rejected=False
    try:check_solution(p,p['rejected_z'])
    except ValueError as exc:
        require('KKT' in str(exc),'Captured rejection changed its meaning');rejected=True
    require(rejected,'Original bad result was incorrectly accepted')
    x,acc,audit=solve_bounded(p)
    for k,v in before.items():require(np.array_equal(v,p[k]),'Regression solve mutated its input: '+k)
    print('CAPTURED_QP_REPAIR_VERIFIED residual='+format(audit['normalized_kkt_residual'],'.12g')+
          ' original_limit='+str(PROFILE['normalized_kkt_tolerance'])+' simulation_steps=0',flush=True)
    return {'status':'CAPTURED_QP_REPAIR_VERIFIED','problem_sha256':CAPTURE_SHA,
            'original_bad_result_still_rejected':rejected,'solver':SOLVER,
            'audit':audit,'solution_x':x.tolist(),'predicted_acceleration':acc.tolist(),
            'inputs_unchanged':True,'physics_steps':0,'controller_motion_qualified':False}

if __name__=='__main__':qualify()
