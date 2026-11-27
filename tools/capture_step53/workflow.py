#!/usr/bin/env python3
"""Bounded lighting-only comparison using the installed single capture engine."""
from __future__ import annotations
import argparse,copy,importlib,os,shutil,subprocess,sys,traceback
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from common import HERE,require,safe,sha,strict_json,publish,encoded,checkpoint,recheck,verify_package,REPLACED,ADDED
from comparison import PROFILES,FRAMES,compare_labels,compare_pixels,preview
WORK='data/lighting_step53'
VIEW='renders/lighting_step53'
BASE='capture_step52_ten_smoke'
REPORT='data/physics_step52_ten_inspection_report.json'
OUTPUTS={'single_soft':'capture_step53_single_soft','neutral':'capture_step53_neutral'}
RETURN='data/lighting_step53_return.zip'


def bind_core(root):
    for rel in ('src','tools/capture_step40'):
        sys.path.insert(0,str(root/rel))
    c=importlib.import_module('capture_core')
    require(Path(c.__file__).resolve()==(root/'tools/capture_step40/capture_core.py').resolve(),
            'Foreign capture module already loaded')
    return c


def occupied_outputs(root):
    outputs=[WORK,VIEW,RETURN]
    for name in OUTPUTS.values():outputs.extend(['data/'+name,'renders/'+name])
    for rel in outputs:require(not safe(root,rel).exists(),'Output occupied; preserve it: '+rel)


def prerequisites(root):
    verify_package();cp=checkpoint(root);occupied_outputs(root)
    blender=shutil.which('blender');require(blender is not None,'Existing Blender executable is required')
    v=subprocess.run([blender,'--version'],capture_output=True,text=True,check=True).stdout
    require(v.splitlines()[0]=='Blender 5.0.1','Use the verified Blender 5.0.1; no installation is performed')
    print('STEP53_PREREQUISITES_CHECKED',flush=True)
    return cp,blender


def request_for(bundle,name):
    from stage_lighting import lighting_spec
    from capture_lighting import SCHEMA
    return {'schema':SCHEMA,'id':name,'inspection_report':bundle['report_relative'],
            'inspection_report_sha256':bundle['input_sha256'][bundle['report_relative']],
            'source_manifest':bundle['source_relative'],'source_sha256':bundle['report']['source_sha256'],
            'lighting':lighting_spec(name)}


def read_capture(root,name,c):
    p=safe(root,f'data/{name}/annotations.json',True);m=c.strict_json(p.read_bytes())
    bundle=c.bind_inputs(root,m['inspection_report'],tuple(m['selected_source_frames']),
                        lighting_request_file=m.get('lighting_request_file'))
    result=c.verify_annotations(root,m,bundle)
    require(m.get('preview',{}).get('path')==f'renders/{name}/index.html','Unexpected preview path')
    raw=c.preview_html(m);require(safe(root,m['preview']['path'],True).read_bytes()==raw and
                                c.sha_bytes(raw)==m['preview']['sha256'],'Preview mismatch')
    saved=c.strict_json(safe(root,f'data/{name}/report.json',True).read_bytes())
    for key,v in result.items():require(saved.get(key)==v,'Capture report differs from independent recheck: '+key)
    require(saved.get('annotations_sha256')==sha(p),'Capture annotations changed')
    return m,bundle,result


def package_return(root,manifests,input_hashes,report):
    require(strict_json(safe(root,WORK+'/report.json',True).read_bytes())==report,'Comparison report changed before bundling')
    require(sha(safe(root,VIEW+'/index.html',True))==report['preview']['sha256'],'Comparison preview changed before bundling')
    compare_labels(manifests)
    files={WORK+'/report.json',WORK+'/plan.json',VIEW+'/index.html',
           'data/step53_lighting_installation.json',REPORT}
    cp=checkpoint(root);files.update(cp['files'])
    for m in manifests.values():
        files.update([m['source_manifest'],m['inspection_report'],m['preview']['path'],
                      f'data/{m["output_name"]}/annotations.json',f'data/{m["output_name"]}/report.json'])
        files.update(i['path'] for i in m['images'])
        if m.get('lighting_request_file'):files.add(m['lighting_request_file'])
    # Native .blend remains local. All source signatures are retained in reports.
    require(not any(f.endswith('.blend') for f in files),'Native animation excluded from return ZIP')
    paths={rel:safe(root,rel,True) for rel in sorted(files)};hashes={rel:sha(p) for rel,p in paths.items()}
    recheck(root,input_hashes)
    for m in manifests.values():
        for im in m['images']:require(hashes[im['path']]==im['file']['sha256'],'Image changed before bundling')
    dest=safe(root,RETURN)
    with ZipFile(dest,'x',compression=ZIP_DEFLATED) as z:
        for rel,p in paths.items():z.write(p,rel)
        z.writestr('return_manifest.json',encoded({'schema':'dancemotion.lighting_return.v1','files':hashes,
                       'native_blend_included':False,'scope':'Three still conditions, not a video sequence or learning experiment'}))
    with ZipFile(dest) as z:
        require(len(z.namelist())==len(paths)+1 and z.testzip() is None,'Return ZIP inventory/CRC failed')
        require(all(c_sha(z.read(rel))==h for rel,h in hashes.items()),'Return ZIP digest mismatch')
    recheck(root,{**input_hashes,**hashes})
    return dest


def c_sha(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()


def execute(root,cmd):
    print('STEP53_EXECUTE '+' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),cwd=root,check=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})


def run(args):
    root=Path(args.project).expanduser().resolve();cp,blender=prerequisites(root)
    if args.check_only:return
    import install
    state,_=install.check(root);require(state=='after','Install the declared lighting boundary before capture')
    c=bind_core(root)
    base,bundle,result=read_capture(root,BASE,c)
    from stage_lighting import lighting_spec
    require(bundle['clip']['stage']['lighting']==lighting_spec('single_small'),'Accepted baseline is not the small-light condition')
    require(len(bundle['plan']['ids'])==10 and len(bundle['clip']['frames'])==1401,'Ten-person checkpoint required')
    print('STEP53_BASELINE_REUSED images=12 poses_unchanged=True',flush=True)
    hashes=dict(bundle['input_sha256']);hashes.update(cp['files'])
    hashes.update({rel:sha(safe(root,rel,True)) for rel in REPLACED+ADDED})
    manifests={'single_small':base};requests={}
    safe(root,WORK).mkdir();safe(root,VIEW).mkdir()
    try:
        for name in OUTPUTS:
            rel=WORK+'/'+name+'.json';publish(safe(root,rel),request_for(bundle,name));requests[name]=rel
            hashes[rel]=sha(safe(root,rel,True))
        plan={'schema':'dancemotion.lighting_comparison.v1','baseline_capture':BASE,
              'source_manifest':bundle['source_relative'],'inspection_report':REPORT,
              'frames':list(FRAMES),'camera_order':list(c.CAMERAS),'person_ids':bundle['plan']['ids'],
              'conditions':{'single_small':{'kind':'reused_accepted_images','lighting':lighting_spec('single_small')},
                **{k:{'kind':'new_capture','request_file':v,'lighting':lighting_spec(k)} for k,v in requests.items()}},
              'new_images':24,'reused_images':12,'physics_steps':0,'animation_rebuilt':False,
              'color_management':'unchanged and equal to baseline; no per-view exposure adjustment'}
        publish(safe(root,WORK+'/plan.json'),plan)
        for profile,name in OUTPUTS.items():
            print('STEP53_CAPTURE_CONDITION '+profile,flush=True)
            execute(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                '--python','tools/capture_step40/capture.py','--','--project',str(root),
                '--inspection-report',REPORT,'--output-name',name,'--frames',','.join(map(str,FRAMES)),
                '--lighting-request',requests[profile]])
            execute(root,[sys.executable,'-B','tools/capture_step40/verify.py','--project',str(root),'--output-name',name])
            manifest,bnd,_=read_capture(root,name,c)
            require(manifest['capture_lighting']==request_for(bundle,profile),'Capture did not use the declared study lighting')
            for rel,h in bnd['input_sha256'].items():
                require(rel not in hashes or hashes[rel]==h,'Input changed between conditions: '+rel)
            manifests[profile]=manifest;hashes.update(bnd['input_sha256'])
        label_checks=compare_labels(manifests)
        pixels=compare_pixels(root,manifests,c)
        recheck(root,hashes)
        html=preview(manifests);publish(safe(root,VIEW+'/index.html'),html)
        report={'schema':'dancemotion.lighting_comparison_result.v1','status':'LIGHTING_IMAGE_LABEL_COMPARISON_VERIFIED',
                'conditions':list(PROFILES),'new_rendered_images':24,'reused_original_images':12,
                'geometric_invariance':label_checks,'pixel_comparisons':pixels,
                'capture_annotations':{k:{'path':f'data/{m["output_name"]}/annotations.json',
                    'sha256':sha(root/f'data/{m["output_name"]}/annotations.json')} for k,m in manifests.items()},
                'preview':{'path':VIEW+'/index.html','sha256':c.sha_bytes(html)},
                'input_sha256':hashes,'inputs_unchanged':True,'simulation_steps':0,'animation_rebuilt':False,
                'native_scene_saved':False,'visibility_evaluated':False,'learned_perception_evaluated':False,
                'visual_appearance_acceptance':'operator_check_required',
                'limitations':['Three declared lighting setups, not arbitrary lighting robustness or training readiness.',
                'RGB8 pixel differences establish changed output, not shadow quality or physical photometric calibration.',
                'Ten scene instances reuse two independent recordings; no interacting multi-person physics.',
                'Original shadows/occlusions may change apparent readability; projected joint centers are not visibility labels.',
                'Native witnesses are local renderer evidence; file hashes are not proof against an untrusted renderer.']}
        publish(safe(root,WORK+'/report.json'),report)
        archive=package_return(root,manifests,hashes,report)
        print('LIGHTING_IMAGE_LABEL_COMPARISON_VERIFIED',flush=True)
        print('Images: 36 total | 12 reused + 24 new | Geometric camera/time label sets: 12 (unchanged across conditions)',flush=True)
        print('STEP53_RETURN_PACKAGE_CREATED '+str(archive),flush=True)
        print('Open '+str(root/VIEW/'index.html')+'; appearance acceptance remains an operator check.',flush=True)
    except BaseException as e:
        failure=safe(root,WORK+'/failure.json')
        if not failure.exists():publish(failure,{'status':'LIGHTING_COMPARISON_STOPPED','error':str(e),
                        'traceback':traceback.format_exc(),'partial_outputs_preserved':True})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.');p.add_argument('--check-only',action='store_true')
    run(p.parse_args())
if __name__=='__main__':
    try:main()
    except Exception as error:print('STEP53_STOP: '+str(error),flush=True);raise
