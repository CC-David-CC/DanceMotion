#!/usr/bin/env python3
"""Metadata-only Step68 review check using explicitly constructed surface masks.

The original 60 Step67 PNG files and annotations are read/copied unchanged.
Surface evidence is constructed only inside TemporaryDirectory by the existing
catalog test fixture. No native geometry measurement, PNG manufacture, rendered
review file, simulation, native-engine import or visibility claim is produced.
"""
from __future__ import annotations
import hashlib
from html.parser import HTMLParser
import importlib
import importlib.util
from itertools import combinations
import json
import os
from pathlib import Path
import posixpath
import shutil
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
WS=HERE.parents[1]
PROJECT=WS/'work/step68_test_project'
PACKAGE=WS/'work/step68_package'
FIXTURE=WS/'work/step68_catalog_design/test_dm68_catalog.py'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def req(ok,message):
    if not ok:raise AssertionError(message)


class RefuseNative:
    def find_spec(self,name,*args):
        if name in ('bpy','mujoco')or name.startswith(('bpy.','mujoco.')):
            raise AssertionError('No native engine is allowed in the metadata review check')


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True);self.scripts=[];self.links=[];self.current=None;self.ids=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if attrs.get('id'):self.ids.append(attrs['id'])
        if tag=='script':self.current={'attrs':attrs,'text':''}
        if tag=='a':self.links.append(attrs['href'])
    def handle_data(self,data):
        if self.current is not None:self.current['text']+=data
    def handle_endtag(self,tag):
        if tag=='script'and self.current is not None:self.scripts.append(self.current);self.current=None


def main():
    started=time.perf_counter();sys.dont_write_bytecode=True;sys.meta_path.insert(0,RefuseNative())
    output=HERE/'review_check.json';req(not output.exists(),'Check receipt is create-only')
    for relative in reversed(('src','tools/capture_step40','tools/observations_step55','tools/occlusion_step59','tools/crowd_step65')):
        sys.path.insert(0,str(PROJECT/relative))
    sys.path.insert(0,str(PACKAGE))
    modules={name:importlib.import_module(name)for name in ('capture_core','capture_cameras','dm55_io','dm55_adapter','dm55_catalog','dm59_measure','dm59_supervision','dm65_catalog')}
    req(all(Path(m.__file__).resolve().is_relative_to(PROJECT)for m in modules.values()),'Foreign inherited module')
    import dm68_catalog,dm68_review
    req(Path(dm68_catalog.__file__).resolve()==PACKAGE/'dm68_catalog.py'and Path(dm68_review.__file__).resolve()==PACKAGE/'dm68_review.py','Wrong production modules')
    spec=importlib.util.spec_from_file_location('constructed_fixture',FIXTURE);fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    watched={p:sha(p)for p in [FIXTURE,PACKAGE/'dm68_catalog.py',PACKAGE/'dm68_review.py',PACKAGE/'run.py',PACKAGE/'dm68_io.py',PACKAGE/'dm68_common.py']}
    source_plan=json.loads((PROJECT/'data/motion_step67/plan.json').read_bytes())
    actual_images={}
    for case in source_plan['cases']:
        for partition in ('fixed','moving'):
            path=PROJECT/f"data/{case['paths'][partition+'_capture']}/annotations.json";watched[path]=sha(path)
            ann=json.loads(path.read_bytes())
            for image in ann['images']:
                watched[PROJECT/image['path']]=sha(PROJECT/image['path'])
                actual_images[(case['name'],image['source_frame'],image['camera_id'])]=(image['path'],image['file']['sha256'])
    with tempfile.TemporaryDirectory(prefix='step68-review-constructed-')as directory:
        root=Path(directory);results=[];proofs=[]
        for name in ('synchronous','cross_phase'):
            f=fixture.create_fixture(PROJECT,root,modules,name)
            req(f['summary']['fixture_scope']=='CONSTRUCTED_SCHEMA_TEST_ONLY_NOT_NATIVE_COMPLETION','Fixture not explicitly marked')
            _,_,_,proof=dm68_catalog.audit_catalog(root,f['case'],f['source'],f['captures'],f['summary'],f['plan'],modules)
            results.append({'case':f['case'],'proof':proof});proofs.append(proof)
        page=Page();raw=dm68_review.review_html(results);page.feed(raw.decode('utf-8'))
        req(len(page.scripts)==2,'Unexpected script inventory')
        embedded=next(s for s in page.scripts if s['attrs'].get('id')=='data')
        req(embedded['attrs'].get('type')=='application/json','Data script type differs')
        data=json.loads(embedded['text'])
        req([c['name']for c in data['cases']]==['synchronous','cross_phase'],'Separate cases merged or renamed')
        req(len({p['episode_id']for p in proofs})==2,'Separate physical performances collapsed')
        req(set(data['states'])==set(modules['dm59_measure'].STATES)and len(data['states'])==7,'Seven-state inventory differs')
        req(set(page.ids)=={'case','frame','all','fixed','empty','cameras','status','heading','summary','target','contributors','headers','counts','images','data'},'Expected control/render targets differ')
        png_paths=set();worlds=set();subset_total=empty_count=target_total=view_count=0
        for ui,result in zip(data['cases'],results):
            case,proof=result['case'],result['proof'];req(ui['frames']==proof['frames']and ui['lineage_tokens']==proof['lineage_tokens'],'UI changed proof values')
            req(len(ui['frames'])==6 and ui['cameras']==case['camera_order'],'Case frame/camera inventory differs')
            expected_subsets={tuple(v)for k in range(6)for v in combinations(ui['cameras'],k)}
            for frame in ui['frames']:
                req(frame['world_sample_id']not in worlds,'World sample identity reused across cases');worlds.add(frame['world_sample_id'])
                req(frame['complete_actor_ids']==['dancer_001']and frame['joint_target_count']==32,'Complete target missing')
                target_total+=32
                req(len(frame['views'])==5 and [v['camera_id']for v in frame['views']]==ui['cameras'],'Wrong image join/order')
                for view in frame['views']:
                    expected_path,expected_hash=actual_images[(case['name'],frame['source_frame'],view['camera_id'])]
                    req((view['png_path'],view['png_sha256'])==(expected_path,expected_hash),'Original PNG reference substituted')
                    resolved=posixpath.normpath(posixpath.join('renders/exposure_step68','../../'+view['png_path']))
                    req(resolved==expected_path and (PROJECT/resolved).is_file(),'Relative original-PNG URL broken')
                    req(view['width']==1280 and view['height']==720,'Original image dimensions changed')
                    req(view['png_path']not in png_paths,'Original PNG duplicated across frame/camera slots');png_paths.add(view['png_path']);view_count+=1
                    req(len(view['surface_state_counts'])==7 and set(view['surface_state_counts'])==set(data['states'])
                        and sum(view['surface_state_counts'].values())==414,'Material outcome inventory differs')
                    req(view['complete_pose_sha256']==frame['complete_pose_sha256'],'View lost its complete target')
                subsets=frame['subsets'];req(len(subsets)==32 and {tuple(s['selected_camera_ids'])for s in subsets}==expected_subsets,'Not all 32 current camera subsets represented')
                subset_total+=len(subsets)
                for subset in subsets:
                    req(subset['complete_pose_sha256']==frame['complete_pose_sha256']and subset['material_sample_count']==414,'Camera selection altered target or material plan')
                    req(subset['exposed_sample_count']+subset['unsupported_sample_count']==414,'Exposure accounting mismatch')
                    req(set(subset['contributing_observation_ids'])<=set(subset['observation_ids']),'Non-current view contributed')
                empty=next(s for s in subsets if not s['selected_camera_ids'])
                req(empty['exposed_sample_count']==0 and empty['unsupported_sample_count']==414 and empty['observation_ids']==[]
                    and empty['contributing_observation_ids']==[]and empty['boundary_unresolved_sample_count']==0
                    and empty['complete_pose_sha256']==frame['complete_pose_sha256'],'Empty selection manufactured exposure or lost target')
                empty_count+=1
        req((len(data['cases']),len(worlds),view_count,len(png_paths),subset_total,target_total,empty_count)==(2,12,60,60,384,384,12),'Total reviewer grid differs')
        req(page.links==['../../data/exposure_step68/report.json','../motion_step67/index.html'],'Top-level relative links differ')
        req(posixpath.normpath(posixpath.join('renders/exposure_step68',page.links[0]))=='data/exposure_step68/report.json','Report link resolves outside intended output')
        atlas=posixpath.normpath(posixpath.join('renders/exposure_step68',page.links[1]));req(atlas=='renders/motion_step67/index.html'and(PROJECT/atlas).is_file(),'Original atlas link broken')
        script=next(s['text']for s in page.scripts if not s['attrs'].get('type'))
        req('image.src="../../"+view.png_path' in script and 'a.href="../../"+views[i].png_path' in script,'JS raw image/link addressing differs from checked path rule')
        req('frame.timestamp_s.toPrecision(17)'in script,'Native timestamp is not preserved to round-trip display precision')
        req('frame.subsets.find(s=>same(s.selected_camera_ids,state.names))'in script and 'state.names=c.cameras.filter' in script,'JS does not choose canonical audited subset')
        req('requestToken' in script and 'if(token!==requestToken)return' in script and 'if(committed)controls(committed)' in script,'Image load race/failure does not retain a committed display')
        node=os.environ.get('CODEX_PRIMARY_RUNTIME_NODE')or shutil.which('node')
        req(node and Path(node).is_file(),'Node syntax checker unavailable')
        checked=subprocess.run([node,'--check'],input=script,text=True,capture_output=True,timeout=20)
        req(checked.returncode==0,'Inline JavaScript syntax error: '+checked.stderr)
        version=subprocess.run([node,'--version'],text=True,capture_output=True,check=True,timeout=10).stdout.strip()
        req(all(sha(p)==h for p,h in watched.items()),'Source changed during metadata-only check')
    evidence={'schema':'dancemotion.step68.constructed_review_metadata_check.v1','status':'CONSTRUCTED_REVIEW_METADATA_CHECK_PASSED',
        'scope':__doc__,'production_modules':{str(p.relative_to(WS)):h for p,h in watched.items()if p.is_relative_to(PACKAGE)},
        'fixture_source_sha256':sha(FIXTURE),'script_sha256':sha(Path(__file__)),
        'original_images_referenced':60,'distinct_source_cases':2,'original_frames_per_case':6,'views_per_frame':5,
        'distinct_world_samples':12,'camera_subsets_per_frame':32,'camera_subset_rows_checked':384,'timestamped_joint_targets_retained':384,
        'empty_subsets_checked':12,'empty_subset_exposed_points':0,'empty_subset_unsupported_points':414,
        'surface_state_keys':list(data['states']),'material_outcomes_per_view':414,'relative_original_png_links_checked':60,
        'existing_atlas_link_checked':True,'planned_report_link_path_checked':True,'native_clock_display_roundtrip_precision':17,
        'inline_javascript_syntax_checked':True,'node_version':version,
        'native_engine_executed':False,'native_measurement_verified':False,'new_images_created':0,'mock_html_saved':False,
        'html_checked_in_memory_only':True,'source_files_unchanged':True,'elapsed_seconds':time.perf_counter()-started,
        'limitations':['Fixture exposure states are arbitrary constructed metadata; they establish no native visibility result.',
                       'Node --check verifies syntax; this check does not execute a browser or visually review the page.',
                       'The report link is checked against its intended future output path; no successful Step68 native report exists here.']}
    with output.open('x')as f:json.dump(evidence,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(evidence['status'],json.dumps({'images':60,'subsets':384,'node':version,'seconds':evidence['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
