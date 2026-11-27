"""Actual recorded states with CONSTRUCTED native/light witnesses and blank PNGs.
No native Blender rendering or lighting quality is established by these tests.
"""
from __future__ import annotations
import argparse,ast,copy,json,math,shutil,struct,subprocess,sys,tempfile,types,unittest,zlib
from pathlib import Path
from unittest.mock import patch
p=argparse.ArgumentParser(add_help=False);p.add_argument('--project',default='.');a,rest=p.parse_known_args()
PROJECT=Path(a.project).resolve();HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(PROJECT/'tools/capture_step40'),str(PROJECT/'src')]
import capture_core as c
import capture_lighting as light
from stage_lighting import lighting_spec
import comparison as comp
import workflow as flow


def png(rgb=(90,100,110),kind=0):
    def chunk(k,b):return struct.pack('>I',len(b))+k+b+struct.pack('>I',zlib.crc32(k+b)&0xffffffff)
    w,h=1280,720;row=bytes(rgb)*w
    # Exercise every PNG row filter on the same constant-color image.
    rows=[];previous=bytes(w*3)
    for y in range(min(h,2)):
        if kind==0:encoded=row
        else:
            enc=bytearray(len(row))
            for i,v in enumerate(row):
                left=row[i-3] if i>=3 else 0;up=previous[i];corner=previous[i-3] if i>=3 else 0
                if kind==1:q=left
                elif kind==2:q=up
                elif kind==3:q=(left+up)//2
                else:
                    pred=left+up-corner;pa,pb,pc=abs(pred-left),abs(pred-up),abs(pred-corner)
                    q=left if pa<=pb and pa<=pc else up if pb<=pc else corner
                enc[i]=(v-q)&255
            encoded=bytes(enc)
        rows.append(bytes([kind])+encoded);previous=row
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(rows[0]+rows[1]*(h-1)))+chunk(b'IEND',b'')


def observation(spec):
    return {'light_count':len(spec['positions_m']),'world_strength':spec['world_strength'],
      'lights':[{'name':f'Room.Light{i:02d}','location_m':pos[:],'power_w':spec['area_power_w'],
                 'size_m':spec['area_size_m'],'normalize':True,'shadows':True,'shadow_jitter':False}
                for i,pos in enumerate(spec['positions_m'],1)]}


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix='step53-constructed-');cls.root=Path(cls.tmp.name)
        root=cls.root
        # Only local test copies receive fabricated native file bytes.
        runtime=json.loads((HERE/'runtime.json').read_bytes());cp=json.loads((HERE/'checkpoint.json').read_bytes())
        for rel in set(runtime)|set(cp['files']):
            dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dest)
        original=json.loads((root/'data/physics_step52_ten_inspection_report.json').read_bytes())
        blend=root/original['blend_file'];blend.parent.mkdir(exist_ok=True);blend.write_bytes(b'CONSTRUCTED TEST FILE, NOT BLENDER')
        original['blend_sha256']=c.sha_file(blend);report_rel='data/test53_inspection.json'
        (root/report_rel).write_bytes(c.json_bytes(original))
        cls.base_bundle=c.bind_inputs(root,report_rel,comp.FRAMES)
        accepted=json.loads((root/'data/capture_step52_ten_smoke/annotations.json').read_bytes())
        cls.manifests={};cls.bundles={}
        for i,label in enumerate(comp.PROFILES):
            b=dict(cls.base_bundle);b['input_sha256']=dict(cls.base_bundle['input_sha256'])
            if label!='single_small':
                rel=f'data/test53_{label}.json';req=flow.request_for(b,label);(root/rel).write_bytes(c.json_bytes(req))
                b.update(lighting_request_file=rel,capture_lighting=light.validate_request(req,b));b['input_sha256'][rel]=c.sha_file(root/rel)
            name='fixture53_'+label;m=c.dataset_header(b,name)
            m['render_settings']=copy.deepcopy(accepted['render_settings']);m['native_checks']=copy.deepcopy(accepted['native_checks'])
            m['native_checks']['inputs_unchanged']=True
            (root/'renders'/name).mkdir(parents=True);(root/'data'/name).mkdir(parents=True)
            for im in accepted['images']:
                item=copy.deepcopy(im);item['path']=c.image_relative(name,im['camera_id'],im['source_frame'])
                (root/item['path']).write_bytes(png((70+i*30,80+i*30,90+i*30)))
                item['file']=c.png_info(root/item['path'],(1280,720))
                if label!='single_small':
                    item['native_witness'].update(materials_before={'sha256':'f'*64,'materials':8},materials_after={'sha256':'f'*64,'materials':8},
                       lighting_before=observation(lighting_spec(label)),lighting_after=observation(lighting_spec(label)))
                m['images'].append(item)
            if label!='single_small':
                rows=[]
                for f in comp.FRAMES:
                    h=next(im for im in m['images'] if im['source_frame']==f)['native_witness']['scene_snapshot_before']
                    record={'source_frame':f,'geometry':{'sha256':h,'frame':f,'subframe':0.0},'materials':{'sha256':'f'*64,'materials':8}}
                    rows.append({'source_frame':f,'before':copy.deepcopy(record),'after':copy.deepcopy(record)})
                m['native_checks']['capture_lighting']={'source_lighting_observation':observation(lighting_spec('single_small')),
                    'effective_lighting_observation':observation(lighting_spec(label)),'sample_invariance':rows,'native_scene_saved':False}
            html=c.preview_html(m);(root/'renders'/name/'index.html').write_bytes(html)
            m['preview']={'path':f'renders/{name}/index.html','sha256':c.sha_bytes(html)}
            (root/'data'/name/'annotations.json').write_bytes(c.json_bytes(m))
            result=c.verify_annotations(root,m,b);result['annotations_sha256']=c.sha_file(root/'data'/name/'annotations.json')
            (root/'data'/name/'report.json').write_bytes(c.json_bytes(result))
            cls.bundles[label]=b;cls.manifests[label]=m
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def reject(self,fn,label='single_soft'):
        m=copy.deepcopy(self.manifests[label]);fn(m)
        with self.assertRaises((ValueError,KeyError,TypeError)):c.verify_annotations(self.root,m,self.bundles[label])
    def test_all_three_constructed_contracts(self):
        for k in comp.PROFILES:
            r=c.verify_annotations(self.root,self.manifests[k],self.bundles[k]);self.assertEqual(r['images'],12);self.assertEqual(r['image_joint_projection_checks'],3840)
    def test_old_default_contract_unchanged(self):
        m=self.manifests['single_small'];self.assertEqual(m['schema'],c.SCHEMA);self.assertNotIn('capture_lighting',m)
    def test_explicit_lighting_has_versioned_contract(self):self.assertEqual(self.manifests['neutral']['schema'],light.CAPTURE_SCHEMA)
    def test_same_actual_ten_person_states(self):
        for m in self.manifests.values():self.assertEqual(m['frames'],self.manifests['single_small']['frames'])
    def test_exact_geometric_invariance(self):self.assertEqual(comp.compare_labels(self.manifests)['joint_projections_per_condition'],3840)
    def test_request_cold_binding(self):
        b=self.bundles['neutral'];fresh=c.bind_inputs(self.root,b['report_relative'],comp.FRAMES,lighting_request_file=b['lighting_request_file']);self.assertEqual(fresh['capture_lighting'],b['capture_lighting'])
    def test_request_pose_field_forbidden(self):
        req=flow.request_for(self.base_bundle,'neutral');req['root_position']=[0,0,0]
        with self.assertRaises(ValueError):light.validate_request(req,self.base_bundle)
    def test_request_wrong_native_report(self):
        req=flow.request_for(self.base_bundle,'neutral');req['inspection_report_sha256']='0'*64
        with self.assertRaises(ValueError):light.validate_request(req,self.base_bundle)
    def test_request_wrong_source(self):
        req=flow.request_for(self.base_bundle,'neutral');req['source_sha256']='0'*64
        with self.assertRaises(ValueError):light.validate_request(req,self.base_bundle)
    def test_request_nonfinite(self):
        req=flow.request_for(self.base_bundle,'neutral');req['lighting']['world_strength']=math.nan
        with self.assertRaises(ValueError):light.validate_request(req,self.base_bundle)
    def test_request_unknown_fields(self):
        req=flow.request_for(self.base_bundle,'neutral');req['lighting']['exposure']=1
        with self.assertRaises(ValueError):light.validate_request(req,self.base_bundle)
    def test_request_owns_values(self):
        req=flow.request_for(self.base_bundle,'neutral');v=light.validate_request(req,self.base_bundle);v['lighting']['positions_m'][0][0]=99
        self.assertNotEqual(v,req)
    def test_changed_request_file_rejected(self):
        b=self.bundles['single_soft'];p=self.root/b['lighting_request_file'];old=p.read_bytes()
        try:
            v=json.loads(old);v['lighting']['area_power_w']=999;p.write_bytes(c.json_bytes(v))
            with self.assertRaises(ValueError):c.verify_annotations(self.root,self.manifests['single_soft'],b)
        finally:p.write_bytes(old)
    def test_missing_lighting_witness(self):self.reject(lambda m:m['native_checks'].pop('capture_lighting'))
    def test_undeclared_relight(self):self.reject(lambda m:m['native_checks'].update(capture_lighting={}),label='single_small')
    def test_wrong_world_strength(self):self.reject(lambda m:m['native_checks']['capture_lighting']['effective_lighting_observation'].update(world_strength=.9))
    def test_wrong_light_size(self):self.reject(lambda m:m['native_checks']['capture_lighting']['effective_lighting_observation']['lights'][0].update(size_m=.2))
    def test_wrong_light_count(self):self.reject(lambda m:m['native_checks']['capture_lighting']['effective_lighting_observation'].update(light_count=9))
    def test_disabled_shadows(self):self.reject(lambda m:m['native_checks']['capture_lighting']['effective_lighting_observation']['lights'][0].update(shadows=False))
    def test_material_change_during_render(self):self.reject(lambda m:m['images'][0]['native_witness']['materials_after'].update(sha256='a'*64))
    def test_geometry_change_during_apply(self):self.reject(lambda m:m['native_checks']['capture_lighting']['sample_invariance'][0]['after']['geometry'].update(sha256='b'*64))
    def test_missing_invariance_sample(self):self.reject(lambda m:m['native_checks']['capture_lighting']['sample_invariance'].pop())
    def test_effective_light_changes_during_render(self):self.reject(lambda m:m['images'][0]['native_witness']['lighting_after'].update(world_strength=.1))
    def test_wrong_frame_in_invariance(self):self.reject(lambda m:m['native_checks']['capture_lighting']['sample_invariance'][0]['after'].update(source_frame=402))
    def test_native_scene_save_claim_rejected(self):self.reject(lambda m:m['native_checks']['capture_lighting'].update(native_scene_saved=True))
    def test_changed_named_recipe_rejected(self):
        ms=copy.deepcopy(self.manifests);ms['neutral']['capture_lighting']['lighting']['area_power_w']=900
        with self.assertRaises(ValueError):comp.compare_labels(ms)
    def test_cross_variant_exposure_change(self):
        ms=copy.deepcopy(self.manifests);ms['neutral']['render_settings']['color_management']['exposure']=1
        with self.assertRaises(ValueError):comp.compare_labels(ms)
    def test_cross_variant_native_snapshot_change(self):
        ms=copy.deepcopy(self.manifests);ms['neutral']['images'][0]['native_witness']['scene_snapshot_before']='0'*64
        with self.assertRaises(ValueError):comp.compare_labels(ms)
    def test_cross_variant_identity_change(self):
        ms=copy.deepcopy(self.manifests);ms['neutral']['images'][0]['people'][0]['id']='other'
        with self.assertRaises(ValueError):comp.compare_labels(ms)
    def test_cross_variant_material_change(self):
        ms=copy.deepcopy(self.manifests);ms['neutral']['images'][0]['native_witness']['materials_before']['sha256']='b'*64
        with self.assertRaises(ValueError):comp.compare_labels(ms)
    def test_original_pose_not_changed_to_match_images(self):self.reject(lambda m:m['frames'][0]['people'][0]['canonical_state']['root_position'].__setitem__(2,.9))
    def test_return_comparison_no_extra_frames(self):
        ms=copy.deepcopy(self.manifests);ms['neutral']['images'].pop()
        with self.assertRaises(ValueError):comp.compare_labels(ms)
    def test_overlay_comparison_has_three_columns_all_labels(self):
        s=comp.preview(self.manifests).decode();self.assertEqual(s.count('<article>'),36);self.assertEqual(s.count('<text '),360)
        self.assertIn('reused accepted capture',s);self.assertNotIn('<script src=',s);self.assertEqual(s.count('Original 1280 × 720 PNG'),36)
    def test_full_pixel_comparison(self):
        stats=comp.compare_pixels(self.root,self.manifests,c)
        self.assertEqual(len(stats),12)
        for row in stats:
            for val in row['comparisons'].values():self.assertFalse(val['decoded_rgb_identical']);self.assertEqual(val['pixels_compared'],1280*720)
    def test_identical_lighting_pixels_do_not_pass(self):
        with patch.object(comp,'decode_rgb',return_value=bytes((1,2,3))):
            with self.assertRaises(ValueError):comp.compare_pixels(self.root,self.manifests,c)
    def test_return_zip_complete_and_create_only(self):
        from zipfile import ZipFile
        root=self.root;work=root/flow.WORK;view=root/flow.VIEW;work.mkdir();view.mkdir()
        receipt=root/'data/step53_lighting_installation.json'
        report={'status':'CONSTRUCTED_COMPARISON_FOR_TEST_ONLY','preview':{'sha256':c.sha_bytes(comp.preview(self.manifests))}}
        try:
            (view/'index.html').write_bytes(comp.preview(self.manifests))
            (work/'plan.json').write_bytes(c.json_bytes({'constructed':True}));(work/'report.json').write_bytes(c.json_bytes(report))
            receipt.write_bytes(c.json_bytes({'constructed':True}))
            hashes={}
            for b in self.bundles.values():hashes.update(b['input_sha256'])
            dest=flow.package_return(root,self.manifests,hashes,report)
            with ZipFile(dest) as z:
                inventory=json.loads(z.read('return_manifest.json'))
                for rel,h in inventory['files'].items():self.assertEqual(c.sha_bytes(z.read(rel)),h)
                self.assertFalse(any(n.endswith('.blend') for n in z.namelist()))
                self.assertEqual(sum(n.endswith('.png') and 'fixture53' in n for n in z.namelist()),36)
            with self.assertRaises(FileExistsError):flow.package_return(root,self.manifests,hashes,report)
            (work/'report.json').write_bytes(b'{}')
            with self.assertRaises(ValueError):flow.package_return(root,self.manifests,hashes,report)
        finally:
            (root/flow.RETURN).unlink(missing_ok=True);receipt.unlink(missing_ok=True);shutil.rmtree(work);shutil.rmtree(view)
    def test_shared_verifier_entry_reads_new_request(self):
        # Use a fresh destination report, not overwriting the fixture report.
        name='fixture53_neutral';rp=self.root/'data'/name/'report.json';old=rp.read_bytes();rp.unlink()
        try:
            r=subprocess.run([sys.executable,'-B',str(PROJECT/'tools/capture_step40/verify.py'),'--project',str(self.root),'--output-name',name],capture_output=True,text=True,timeout=120)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        finally:
            rp.unlink(missing_ok=True);rp.write_bytes(old)


class PNGTests(unittest.TestCase):
    def test_all_five_filters_decode_identically(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.png';expected=bytes((11,37,129))*(1280*720)
            for f in range(5):
                p.write_bytes(png((11,37,129),f));self.assertEqual(comp.decode_rgb(p,c),expected)
    def test_pixels_not_png_metadata_determine_change(self):
        a=bytes([1,2,3,4,5,6]);self.assertTrue(comp.pixel_statistics(a,a)['decoded_rgb_identical'])
        self.assertFalse(comp.pixel_statistics(a,bytes([2,2,3,4,5,6]))['decoded_rgb_identical'])
    def test_nonmatching_pixel_sizes_rejected(self):
        with self.assertRaises(ValueError):comp.pixel_statistics(bytes(6),bytes(3))
    def test_invalid_png_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.png';p.write_bytes(b'NOT A PNG')
            with self.assertRaises(ValueError):comp.decode_rgb(p,c)


class NativeBoundaryTests(unittest.TestCase):
    def prepare(self,mutation=None):
        scene=types.SimpleNamespace(frame_current=0,frame_subframe=0.,geometry='a'*64,materials='b'*64,lighting='source')
        def setframe(f,subframe=0.):scene.frame_current=f;scene.frame_subframe=subframe
        scene.frame_set=setframe
        bpy=types.SimpleNamespace(context=types.SimpleNamespace(scene=scene,view_layer=types.SimpleNamespace(update=lambda:None)))
        bundle={'clip':{'stage':{'lighting':lighting_spec('single_small')}},'capture_lighting':{'lighting':lighting_spec('neutral')},'selected':[{'frame':401},{'frame':751},{'frame':1101}]}
        def snapshot(*args):return {'sha256':scene.geometry,'frame':scene.frame_current,'subframe':scene.frame_subframe}
        def material(*args):return {'sha256':scene.materials,'materials':8}
        def apply(b,s,spec):
            scene.lighting='new'
            if mutation:mutation(scene)
            return observation(spec)
        with patch('stage_scene.apply_lighting',apply),patch('stage_scene.verify_lighting',lambda b,s,spec:observation(spec)),patch('lighting_study.nonlighting_snapshot',snapshot),patch.object(light,'material_snapshot',material):
            return light.prepare_native(bpy,bundle,(1280,720)),scene
    def test_only_lights_change_in_constructed_native_boundary(self):
        r,s=self.prepare();self.assertEqual(len(r['sample_invariance']),3);self.assertFalse(r['native_scene_saved'])
    def test_native_material_mutation_rejected(self):
        with self.assertRaises(ValueError):self.prepare(lambda s:setattr(s,'materials','c'*64))
    def test_native_geometry_mutation_rejected(self):
        with self.assertRaises(ValueError):self.prepare(lambda s:setattr(s,'geometry','d'*64))
    def test_material_node_values_are_hashed(self):
        inp=types.SimpleNamespace(name='Base Color',default_value=[.1,.2,.3,1.])
        node=types.SimpleNamespace(name='Shader',type='BSDF_PRINCIPLED',mute=False,inputs=[inp])
        mat=types.SimpleNamespace(name='Body',use_nodes=True,animation_data=None,diffuse_color=[.1,.2,.3,1.],node_tree=types.SimpleNamespace(nodes=[node],links=[],animation_data=None))
        scene=types.SimpleNamespace(objects=[types.SimpleNamespace(type='MESH',data=types.SimpleNamespace(materials=[mat]))])
        a=light.material_snapshot(scene);inp.default_value[0]=.7;self.assertNotEqual(a,light.material_snapshot(scene))
    def test_unknown_material_nodes_rejected(self):
        node=types.SimpleNamespace(name='Script',type='SCRIPT',mute=False,inputs=[])
        mat=types.SimpleNamespace(name='Body',use_nodes=True,animation_data=None,node_tree=types.SimpleNamespace(nodes=[node],links=[],animation_data=None))
        s=types.SimpleNamespace(objects=[types.SimpleNamespace(type='MESH',data=types.SimpleNamespace(materials=[mat]))])
        with self.assertRaises(ValueError):light.material_snapshot(s)
    def test_one_shared_render_call_no_rebake(self):
        text=(PROJECT/'tools/capture_step40/capture.py').read_text();tree=ast.parse(text)
        calls=[n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,(ast.Attribute,ast.Name))]
        self.assertEqual(calls.count('render'),1);self.assertFalse(set(calls)&{'save_as_mainfile','mj_step','set_actor','bake_samples','build_scene'})
    def test_existing_shared_light_adapter_is_used(self):
        self.assertIn('from stage_scene import apply_lighting, verify_lighting',(PROJECT/'tools/capture_step40/capture_lighting.py').read_text())
    def test_occupied_destination_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/flow.WORK).mkdir(parents=True)
            with self.assertRaises(ValueError):flow.occupied_outputs(root)
    def test_tolerances_not_relaxed(self):self.assertEqual(c.GEOMETRY_TOLERANCE_M,1e-6);self.assertEqual(c.PROJECTION_TOLERANCE_PX,.002)

if __name__=='__main__':
    print(__doc__,flush=True);unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
