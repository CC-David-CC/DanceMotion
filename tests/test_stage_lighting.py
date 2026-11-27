"""Pure controls and study contracts; no native Blender rendering occurs here."""
import ast
import copy
import hashlib
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import box_stage as stage
from stage_lighting import PRESETS, CEILING_POSITIONS, lighting_spec, validate_lighting
from lighting_study import variants, fixed_source, verify_provenance, owned_path, png_header

class LightingTests(unittest.TestCase):
    def test_neutral_matches_historical_source(self):
        self.assertEqual(lighting_spec(),{'profile':'neutral_area_lights.v1',
            'engine':'BLENDER_EEVEE','world_strength':0.08,'area_power_w':1000.,
            'area_size_m':4.,'positions_m':[[-4.,-2.5,3.8],[-4.,2.5,3.8],
                                         [4.,-2.5,3.8],[4.,2.5,3.8]]})
        self.assertEqual(stage.digest(stage.stage_spec()),
                         '94c9a4b1acc9d2365fcf8ba22ce3562f60f8b8585383589ead8c8adfb6b2857f')

    def test_named_presets_use_one_explicit_shape(self):
        for p in PRESETS:
            a=lighting_spec(p)
            self.assertIs(validate_lighting(a),a)
            self.assertEqual(set(a),set(lighting_spec()))

    def test_emitter_size_comparison_is_single_variable(self):
        soft=lighting_spec('single_soft');small=lighting_spec('single_small')
        self.assertEqual({k for k in soft if soft[k]!=small[k]},{'area_size_m'})
        self.assertEqual(soft['positions_m'],[[4.,2.5,3.8]])
        self.assertEqual(small['area_size_m'],0.25)

    def test_factory_copies_are_independent(self):
        a=lighting_spec();a['positions_m'][0][0]=999
        self.assertEqual(lighting_spec()['positions_m'][0][0],-4)

    def test_unknown_preset_rejected(self):
        for name in ('random','',None,123):
            with self.subTest(name=name),self.assertRaises(ValueError):lighting_spec(name)

    def test_numeric_boundaries_accepted(self):
        for k,values in {'area_power_w':(0,10000),'area_size_m':(.05,4),
                         'world_strength':(0,1)}.items():
            for x in values:
                a=lighting_spec();a[k]=x;validate_lighting(a)

    def test_invalid_numeric_parameters_rejected(self):
        for key in ('area_power_w','area_size_m','world_strength'):
            for x in (math.nan,math.inf,-math.inf,True,False,'1',None,[],{}):
                a=lighting_spec();a[key]=x
                with self.subTest(key=key,x=x),self.assertRaises(ValueError):validate_lighting(a)
        for k,x in (('area_power_w',-1),('area_power_w',10001),('area_size_m',0),
                    ('area_size_m',4.01),('world_strength',-0.01),('world_strength',1.01)):
            a=lighting_spec();a[k]=x
            with self.subTest(key=k,x=x),self.assertRaises(ValueError):validate_lighting(a)

    def test_missing_or_unknown_fields_rejected(self):
        for k in lighting_spec():
            a=lighting_spec();del a[k]
            with self.subTest(key=k),self.assertRaises(ValueError):validate_lighting(a)
        a=lighting_spec();a['randomize']=True
        with self.assertRaises(ValueError):validate_lighting(a)
        for a in (None,[],3):
            with self.assertRaises(ValueError):validate_lighting(a)

    def test_engine_and_profile_cannot_silently_change(self):
        for k in ('engine','profile'):
            a=lighting_spec();a[k]='different'
            with self.assertRaises(ValueError):validate_lighting(a)

    def test_duplicate_missing_or_excess_lights_rejected(self):
        for value in ([],[list(CEILING_POSITIONS[0])]*2,
                      [list(CEILING_POSITIONS[0])]*5,None,'lights'):
            a=lighting_spec();a['positions_m']=value
            with self.assertRaises(ValueError):validate_lighting(a)

    def test_position_and_vector_contract(self):
        for value in ([4,2.5,3.7],[40,2.5,3.8],[4,2.5],[4,2.5,math.nan],
                      ['4',2.5,3.8],None,(4,2.5,3.8)):
            a=lighting_spec();a['positions_m']=[value]
            with self.subTest(value=value),self.assertRaises(ValueError):validate_lighting(a)

    def test_any_distinct_subset_of_ceiling_fixtures(self):
        import itertools
        for n in range(1,5):
            for subset in itertools.combinations(CEILING_POSITIONS,n):
                a=lighting_spec();a['positions_m']=[list(p) for p in subset]
                validate_lighting(a)

    def test_custom_numeric_controls_are_explicit_source(self):
        a=stage.stage_spec('single_small');a['lighting']['area_power_w']=420
        a['lighting']['area_size_m']=1.2;a['lighting']['world_strength']=0.03
        stage.validate_stage(a)

    def test_lighting_does_not_relax_camera_contract(self):
        a=stage.stage_spec('single_small');a['capture_rig']['cameras'][0]['location_m'][0]+=.01
        with self.assertRaises(ValueError):stage.validate_stage(a)
        a=stage.stage_spec('single_soft');a['room']['interior_m'][0]=20
        with self.assertRaises(ValueError):stage.validate_stage(a)

    def test_unknown_top_level_fields_still_rejected(self):
        a=stage.stage_spec();a['randomize']=True
        with self.assertRaises(ValueError):stage.validate_stage(a)
        a=stage.stage_spec();a.pop('lighting')
        with self.assertRaises(ValueError):stage.validate_stage(a)

    def test_every_count_and_phase_has_exact_invariant_motion_and_rig(self):
        # Equality of all source values is stronger than rerunning geometry on
        # identical motion under each preset. Existing StageTests still retain
        # their twenty full 96-frame geometric tests, without any modification.
        for n in range(1,11):
            for choreography in ('unison','staggered'):
                base=stage.build_clip(n,choreography)
                for preset,c in variants(base).items():
                    with self.subTest(n=n,choreography=choreography,preset=preset):
                        self.assertEqual(fixed_source(c),fixed_source(base))
                        stage.validate_stage(c['stage'])

    def test_analysis_accepts_new_lighting_without_changing_motion(self):
        for preset in ('single_soft','single_small'):
            c=stage.build_clip(1,'unison',preset)
            r=stage.analyze_clip(c)
            self.assertEqual(r['person_states_checked'],96)
            self.assertLess(r['maximum_material_anchor_drift_m'],1e-12)

    def test_variants_preserve_source_and_do_not_alias(self):
        c=stage.build_clip(3);old=copy.deepcopy(c);v=variants(c)
        self.assertEqual(c,old)
        for x in v.values():self.assertEqual(fixed_source(x),fixed_source(c))
        v['single_small']['frames'][0]['people'][0]['root_position'][2]=999
        self.assertEqual(c,old)
        self.assertNotEqual(v['neutral']['frames'],v['single_small']['frames'])

    def test_preset_order_and_determinism(self):
        c=stage.build_clip(1)
        self.assertEqual(tuple(variants(c)),PRESETS)
        self.assertEqual(variants(c),variants(c))

    def fixture_report(self):
        return {'schema':'dancemotion.inspection_scene.v1','status':'INSPECTION_SCENE_VERIFIED',
            'verified_after_native_file_reopen':True,'source_sha256':'source','blend_sha256':'blend',
            'box_stage':{'native_checks':{'status':'BOX_STAGE_NATIVE_VERIFIED'}}}

    def test_provenance_accepts_completed_matching_evidence(self):
        verify_provenance(self.fixture_report(),'source','blend')

    def test_provenance_rejects_missing_evidence(self):
        for key in self.fixture_report():
            r=self.fixture_report();del r[key]
            with self.subTest(key=key),self.assertRaises(ValueError):verify_provenance(r,'source','blend')
        r=self.fixture_report();r['verified_after_native_file_reopen']='true'
        with self.assertRaises(ValueError):verify_provenance(r,'source','blend')

    def test_provenance_rejects_modified_native_file_or_source(self):
        for source,blend in (('changed','blend'),('source','changed')):
            with self.assertRaises(ValueError):verify_provenance(self.fixture_report(),source,blend)

    def test_owned_paths_reject_escape_and_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            self.assertEqual(owned_path('data/foo',root),root/'data/foo')
            for p in ('/tmp/x','../x','data/../../x'):
                with self.assertRaises(ValueError):owned_path(p,root)
            (root/'data').symlink_to('/tmp',target_is_directory=True)
            with self.assertRaises(ValueError):owned_path('data/foo',root)

    def png(self,width=2,height=1):
        def chunk(t,data):return struct.pack('>I',len(data))+t+data+struct.pack('>I',zlib.crc32(t+data))
        return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))
                +chunk(b'IDAT',zlib.compress(b'\x00'+b'\xff\x00\x00'*width))+chunk(b'IEND',b''))

    def test_image_header_and_digest(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.png';p.write_bytes(self.png());v=png_header(p,(2,1))
            self.assertEqual(v['sha256'],hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(v['bytes'],p.stat().st_size)
            with self.assertRaises(ValueError):png_header(p,(1280,720))
            p.write_bytes(b'invalid')
            with self.assertRaises(ValueError):png_header(p,(2,1))

    def test_preview_reuses_shared_lighting_adapter_not_another_scene(self):
        text=(ROOT/'src/lighting_study.py').read_text();tree=ast.parse(text)
        calls=[n.func for n in ast.walk(tree) if isinstance(n,ast.Call)]
        self.assertTrue(any(isinstance(f,ast.Name) and f.id=='apply_lighting' for f in calls))
        for forbidden in ('save_as_mainfile','primitive_cube_add','def make_actor','def set_actor',
                          'bake_samples(', 'keyframe_insert(', 'import torch', 'shape_key_add('):
            self.assertNotIn(forbidden,text)

    def test_world_adapter_avoids_deprecated_use_nodes(self):
        tree=ast.parse((ROOT/'src/stage_scene.py').read_text())
        for function in (n for n in tree.body if isinstance(n,ast.FunctionDef)
                         and n.name in ('apply_lighting','verify_lighting')):
            self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr=='use_nodes'
                                 for n in ast.walk(function)))

if __name__=='__main__':unittest.main()
