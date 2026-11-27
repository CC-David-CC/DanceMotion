#!/usr/bin/env python3
"""Create a temporal index and delivery demonstration; existing artifacts are read-only."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED
from dm56_shared import bind, HERE, WORK, VIEW, RETURN


def unoccupied(root):
    from dm55_io import require,safe
    for rel in (WORK,VIEW,RETURN):
        require(not safe(root,rel,exists=False).exists(),'Output occupied; preserve it: '+rel)


def plan_for(package, hashes):
    return {'schema':'dancemotion.temporal_observation_plan.v1','package_sha256':package,
            'source_sha256':hashes,'writes_only':[WORK,VIEW,RETURN],'source_replacements':[],
            'shared_reader':'tools/observations_step55/dm55_catalog.py::Catalog.inputs',
            'new_rgb_images':0,'simulation_steps':0,'geometry_queries':0,'models_trained':0,
            'scope':'Causal delivery of accepted images under explicit withholding schedules; no network or model simulation.'}


def execute(root, cmd):
    print('STEP56_EXECUTE '+' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),cwd=root,check=True,
                   env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'})


def archive_result(root):
    from dm55_io import safe,strict,require,file_hash,encoded,digest,recheck
    report=strict(safe(root,WORK+'/report.json').read_bytes())
    require(report['status']=='TEMPORAL_OBSERVATIONS_VERIFIED','No completed temporal verification')
    paths=[]
    for rel in (WORK,VIEW):
        paths += [p.relative_to(root).as_posix() for p in safe(root,rel,exists=False).rglob('*') if p.is_file()]
    paths=sorted(paths); hashes={p:file_hash(safe(root,p)) for p in paths}
    for p,sha in report['output_sha256'].items():require(hashes.get(p)==sha,'Output changed before packaging')
    dest=safe(root,RETURN,exists=False)
    with ZipFile(dest,'x',compression=ZIP_DEFLATED) as z:
        for p in paths:z.write(safe(root,p),p)
        z.writestr('return_manifest.json',encoded({'schema':'dancemotion.temporal_observation_return.v1','files':hashes,
            'original_image_bytes_included':False,'source_truth_included':False,
            'scope':'New indices and delivery traces; resolves against unchanged Step52 and Step55 evidence.'}))
    with ZipFile(dest) as z:
        require(z.testzip() is None and len(z.namelist())==len(paths)+1,'Return ZIP failed')
        for p,sha in hashes.items():require(digest(z.read(p))==sha,'ZIP hash mismatch')
    recheck(root,hashes)
    return dest


def run(root):
    root=Path(root).expanduser().resolve();bind(root)
    from dm55_io import safe,publish,write_bytes
    from dm56_adapter import package_check,load_accepted,build_catalog
    from dm56_temporal import build_schedules,replay
    from dm56_review import render_page
    unoccupied(root); package=package_check();a=load_accepted(root)
    print(f'STEP56_ACCEPTED_INPUTS_VERIFIED images=100 prior_artifacts={len(a.hashes)} source_replacements=0',flush=True)
    execute(root,[sys.executable,'-B',HERE/'test_step56.py','--project',root])
    a.store.recheck_all();unoccupied(root)
    data=safe(root,WORK,exists=False);view=safe(root,VIEW,exists=False)
    data.mkdir(parents=True,exist_ok=False)
    try:
        view.mkdir(parents=True,exist_ok=False)
        publish(data/'plan.json',plan_for(package,a.hashes))
        c=build_catalog(a); schedules=build_schedules(c)
        trace={'schema':'dancemotion.temporal_delivery_trace.v1','scenarios':{}}
        for i,s in enumerate(schedules['scenarios'],1):
            trace['scenarios'][s['id']]=replay(c,a.store,s['events'],schedules['history_limit_samples_per_stream'])
            print(f'STEP56_DELIVERY_CHECK {i}/{len(schedules["scenarios"])} {s["label"]}',flush=True)
        for name,value in [('observations',c.observations),('supervision',c.supervision),
                           ('artifacts',{'schema':'dancemotion.artifact_registry.v1','items':c.assets}),
                           ('delivery_schedules',schedules),('delivery_trace',trace)]:
            publish(data/(name+'.json'),value)
        write_bytes(view/'index.html',render_page(c,a.store,schedules,trace))
        write_bytes(view/'review.js',(HERE/'review.js').read_bytes())
        print('STEP56_TEMPORAL_INDEX_WRITTEN observations=100 world_samples=25 delivery_scenarios=16',flush=True)
        execute(root,[sys.executable,'-B',HERE/'dm56_verify.py','--project',root])
        a.store.recheck_all();dest=archive_result(root);a.store.recheck_all()
        print('STEP56_RETURN_PACKAGE_CREATED '+str(dest),flush=True)
        print('Open '+str(view/'index.html')+'; causal delivery is not learned tracking or fusion.',flush=True)
    except BaseException as error:
        failure=data/'failure.json'
        if not failure.exists():
            publish(failure,{'status':'TEMPORAL_OBSERVATION_STOPPED','error_type':type(error).__name__,
                            'error':str(error),'partial_outputs_preserved':True,'traceback':traceback.format_exc()})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    run(p.parse_args().project)
if __name__=='__main__':
    try: main()
    except Exception as error: print('STEP56_STOP: '+str(error),flush=True);raise
