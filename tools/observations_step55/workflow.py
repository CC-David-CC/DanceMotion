#!/usr/bin/env python3
"""Build and verify an additive index over the accepted capture files."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED
from dm55_io import *
from dm55_adapter import HERE,WORK,VIEW,RETURN,package_check,load_accepted,build_catalog,examples
from dm55_review import render_page


def unoccupied(root):
    for rel in (WORK,VIEW,RETURN):
        require(not safe(root,rel,exists=False).exists(),'Output occupied; preserve it: '+rel)


def execute(root,cmd):
    print('STEP55_EXECUTE '+' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),cwd=root,check=True,
                   env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'})


def archive_result(root):
    paths=sorted(p.relative_to(root).as_posix() for folder in (WORK,VIEW) for p in safe(root,folder,exists=False).rglob('*') if p.is_file())
    hashes={p:file_hash(safe(root,p)) for p in paths}
    report=strict(safe(root,WORK+'/report.json').read_bytes())
    require(report['status']=='OBSERVATION_INDEX_VERIFIED','No verified index to package')
    for rel,sha in report['output_sha256'].items():require(hashes.get(rel)==sha,'Output changed before packaging')
    dest=safe(root,RETURN,exists=False)
    with ZipFile(dest,'x',compression=ZIP_DEFLATED) as z:
        for rel in paths:z.write(safe(root,rel),rel)
        z.writestr('return_manifest.json',encoded({'schema':'dancemotion.observation_index_return.v1','files':hashes,
                   'source_images_included':False,'source_truth_included':False,
                   'scope':'New indices, source hashes, selection examples and diagnostic page. Requires the unchanged Step54 source files to resolve references.'}))
    with ZipFile(dest) as z:
        require(len(z.namelist())==len(hashes)+1 and z.testzip() is None,'Return ZIP integrity failed')
        for rel,sha in hashes.items():require(digest(z.read(rel))==sha,'Return ZIP hash mismatch')
    recheck(root,hashes)
    return dest


def run(root,check_only=False):
    root=Path(root).expanduser().resolve()
    package=package_check();unoccupied(root)
    accepted=load_accepted(root)
    print('STEP55_ACCEPTED_INPUTS_VERIFIED images=36 prior_artifacts='+str(len(accepted.hashes))+' source_replacements=0',flush=True)
    if check_only:return
    execute(root,[sys.executable,'-B',HERE/'test_step55.py','--project',root])
    accepted.store.recheck_all();unoccupied(root)
    data=safe(root,WORK,exists=False);view=safe(root,VIEW,exists=False)
    data.mkdir(parents=True,exist_ok=False)
    try:
        view.mkdir(parents=True,exist_ok=False)
        publish(data/'plan.json',{'schema':'dancemotion.observation_index_plan.v1','package_sha256':package,
                    'source_sha256':accepted.hashes,'writes_only':[WORK,VIEW,RETURN],
                    'source_replacements':[],'new_rgb_images':0,'simulation_steps':0,'models_trained':0,
                    'verification_scope':'File integrity, observation/truth references and camera-subset selection; not native geometric recertification.'})
        c=build_catalog(accepted);selections=examples(c)
        publish(data/'observations.json',c.observations)
        publish(data/'supervision.json',c.supervision)
        publish(data/'artifacts.json',{'schema':'dancemotion.artifact_registry.v1','items':c.assets})
        publish(data/'selections.json',selections)
        write_bytes(view/'index.html',render_page(c,accepted.store,selections))
        write_bytes(view/'review.js',(HERE/'review.js').read_bytes())
        print('STEP55_OBSERVATION_INDEX_WRITTEN observations='+str(len(c.by_id))+' groups='+str(len(selections['groups'])),flush=True)
        execute(root,[sys.executable,'-B',HERE/'dm55_verify.py','--project',root])
        accepted.store.recheck_all()
        archive=archive_result(root)
        accepted.store.recheck_all()
        print('STEP55_RETURN_PACKAGE_CREATED '+str(archive),flush=True)
        print('Open '+str(view/'index.html')+'; selection is not learned fusion.',flush=True)
    except BaseException as error:
        failure=data/'failure.json'
        if not failure.exists():publish(failure,{'status':'OBSERVATION_INDEX_STOPPED','error_type':type(error).__name__,
                'error':str(error),'partial_outputs_preserved':True,'traceback':traceback.format_exc()})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--check-only',action='store_true');a=p.parse_args();run(a.project,a.check_only)
if __name__=='__main__':
    try:main()
    except Exception as e:print('STEP55_STOP: '+str(e),flush=True);raise
