"""Primitive alignment regressions; numerical checks, NOT native Blender runs."""
import ast
import math
from pathlib import Path
import random
import struct
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from primitive_transforms import cylinder_transform
from kinematics import make_dancer
from surface_geometry import body_capsules

# Canonical Step 33 varied, frame 110, dancer_001, neck_to_head.
FAIL_A = (2.3447189478058444e-05, -1.197515451204822, 1.5960608584454814)
FAIL_B = (3.800061742995679e-05, -1.197515451204822, 1.7760608578571417)


def f32(v):
    return struct.unpack('f', struct.pack('f', v))[0]


def matrix(q):
    # Independent standard quaternion-to-matrix formula (row-major).
    w,x,y,z = q
    return ((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)),
            (2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)),
            (2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)))


def quantized_endpoints(transform):
    """Emulate float storage, quaternion normalization and matrix composition.

    This independent arithmetic probe is NOT Blender's dependency graph, FCurve
    evaluation, or file save/readback. Native acceptance remains mandatory.
    """
    loc,q,scale = transform
    loc,q,scale = (tuple(f32(v) for v in values) for values in (loc,q,scale))
    norm2 = f32(0)
    for v in q:
        norm2 = f32(norm2+f32(v*v))
    inverse = f32(1/f32(math.sqrt(norm2)))
    q = tuple(f32(v*inverse) for v in q)
    m = matrix(q)
    col = tuple(f32(f32(m[i][2])*scale[2]) for i in range(3))
    return tuple(tuple(f32(loc[i]+f32(s*col[i])) for i in range(3)) for s in (-.5,.5))


class PrimitiveTransformTests(unittest.TestCase):
    def check_transform(self,a,b,radius=.045):
        location,q,scale = cylinder_transform(a,b,radius)
        self.assertAlmostEqual(math.hypot(*q),1.,places=14)
        self.assertEqual(scale[:2],(radius,radius))
        m=matrix(q)
        for sign,expected in ((-.5,a),(.5,b)):
            endpoint=tuple(location[i]+sign*scale[2]*m[i][2] for i in range(3))
            self.assertLess(math.dist(endpoint,expected),1e-12)
        actual=quantized_endpoints((location,q,scale))
        error=max(math.dist(p,e) for p,e in zip(actual,(a,b)))
        self.assertLessEqual(error,1e-6)
        return error

    def test_reported_neck_segment(self):
        self.check_transform(FAIL_A,FAIL_B)

    def test_reported_case_has_lost_float32_cosine(self):
        a,b=(tuple(f32(v) for v in p) for p in (FAIL_A,FAIL_B))
        d=tuple(f32(v-u) for u,v in zip(a,b))
        length=f32(math.sqrt(f32(f32(d[0]*d[0])+f32(d[2]*d[2]))))
        self.assertEqual(f32(d[2]/length),1.)
        self.assertGreater(d[0],1e-5)
        # A zero-angle answer discards real lateral displacement, not just
        # harmless rounding in the final stored transform.
        self.assertGreater(abs(d[0])/2,7e-6)

    def test_sample_110_witness_still_matches_generated_recipe(self):
        from upper_phrase import build_clip
        p=build_clip(1,'varied')['frames'][109]['people'][0]
        positions,_=make_dancer().forward(p['local_rotations'],p['root_position'])
        self.assertEqual(positions['neck'],FAIL_A)
        self.assertEqual(positions['head'],FAIL_B)

    def test_six_axes(self):
        for axis in range(3):
            for sign in (-1,1):
                a=(4.,-1.2,1.7);b=list(a);b[axis]+=sign*.18
                with self.subTest(axis=axis,sign=sign):self.check_transform(a,b)

    def test_tiny_tilts_at_both_poles_and_multiple_azimuths(self):
        for dz in (-.18,.18):
            for amount in (1e-12,1e-9,1e-7,1e-5,1e-4,1e-2):
                for i in range(8):
                    angle=i*math.pi/4;a=(4.,-1.2,1.7)
                    b=(a[0]+amount*math.cos(angle),a[1]+amount*math.sin(angle),a[2]+dz)
                    with self.subTest(dz=dz,amount=amount,azimuth=i):self.check_transform(a,b)

    def test_length_does_not_select_another_orientation(self):
        d=(2e-5,-3e-5,1.)
        reference=cylinder_transform((0.,0.,0.),d,.04)[1]
        for k in (1e-7,1e-4,.1,10.,100.):
            q=cylinder_transform((0.,0.,0.),tuple(k*x for x in d),.04)[1]
            self.assertLess(min(math.dist(q,reference),math.dist(q,tuple(-x for x in reference))),1e-14)

    def test_up_convention_away_from_poles(self):
        for d in ((1.,0.,0.),(0.,1.,0.),(1.,2.,3.),(-1.,3.,-.001),(1e-12,0.,.18)):
            q=cylinder_transform((0.,0.,0.),d,.04)[1];m=matrix(q)
            length=math.hypot(*d);z=tuple(x/length for x in d)
            up=(-z[2]*z[0],-z[2]*z[1],z[0]*z[0]+z[1]*z[1])
            norm=math.hypot(*up);expected=tuple(x/norm for x in up)
            self.assertLess(math.dist(tuple(m[i][1] for i in range(3)),expected),1e-14)

    def test_exact_poles_have_explicit_right_handed_roll(self):
        for sign in (-1,1):
            m=matrix(cylinder_transform((0.,0.,0.),(0.,0.,float(sign)),.04)[1])
            self.assertEqual(tuple(m[i][0] for i in range(3)),(1.,0.,0.))
            self.assertEqual(tuple(m[i][1] for i in range(3)),(0.,float(sign),0.))

    def test_reversing_segment_reverses_axis_not_endpoints(self):
        self.check_transform(FAIL_B,FAIL_A)

    def test_no_input_mutation_and_repeatability(self):
        a=list(FAIL_A);b=list(FAIL_B);before=(a[:],b[:])
        first=cylinder_transform(a,b,.045)
        self.assertEqual(first,cylinder_transform(a,b,.045));self.assertEqual((a,b),before)

    def test_invalid_input_rejected(self):
        for p in ((True,0.,0.),(math.nan,0.,0.),(math.inf,0.,0.),(0.,0.),'xyz',None):
            with self.subTest(point=p),self.assertRaises(ValueError):cylinder_transform(p,(0.,0.,1.),.04)
            with self.subTest(point=p),self.assertRaises(ValueError):cylinder_transform((0.,0.,0.),p,.04)
        for r in (True,0.,-.04,math.nan,math.inf,'0.04',None):
            with self.subTest(radius=r),self.assertRaises(ValueError):cylinder_transform((0.,0.,0.),(0.,0.,1.),r)

    def test_collapsed_nonzero_and_nonfinite_difference_rejected(self):
        for b in ((0.,0.,0.),(0.,0.,1e-10)):
            with self.assertRaises(ValueError):cylinder_transform((0.,0.,0.),b,.04)
        with self.assertRaises(ValueError):cylinder_transform((-1e308,0.,0.),(1e308,0.,0.),.04)

    def test_random_room_scale_segments(self):
        rng=random.Random(3303)
        worst=0.
        for _ in range(2000):
            a=(rng.uniform(-6,6),rng.uniform(-4,4),rng.uniform(.2,2))
            d=tuple(rng.uniform(-1,1) for _ in range(3));length=math.hypot(*d)
            b=tuple(x+.4*v/length for x,v in zip(a,d))
            worst=max(worst,self.check_transform(a,b))
        print(f'Random segment float32-emulation maximum: {worst:.12g} m',flush=True)

    def test_all_current_phrase_arrangements_and_original_motion(self):
        from upper_phrase import build_clip
        from make_releve_sequence import build_clip as original
        rig=make_dancer();caps=[c for c in body_capsules(rig) if c.start!=c.end]
        total=0;worst=0.
        for mode,clip in [('original',original())]+[(m,build_clip(10,m)) for m in ('unison','staggered','varied')]:
            for frame in clip['frames']:
                for p in frame['people']:
                    positions,_=rig.forward(p['local_rotations'],p['root_position'])
                    for c in caps:
                        a,b=positions[c.start],positions[c.end]
                        actual=quantized_endpoints(cylinder_transform(a,b,c.radius))
                        error=max(math.dist(x,y) for x,y in zip(actual,(a,b)))
                        self.assertLessEqual(error,1e-6,(mode,frame['frame'],p['id'],c.name,error))
                        worst=max(worst,error);total+=1
        print(f'All-sample transform sweep: {total} cylinders; float32-emulation maximum={worst:.12g} m',flush=True)

    def test_inversion_directions(self):
        rig=make_dancer();caps=body_capsules(rig)
        for angle in (0,45,90,135,180):
            a=math.radians(angle)/2
            positions,_=rig.forward({'pelvis':(math.cos(a),math.sin(a),0.,0.)},(0.,0.,2.))
            for c in caps:
                if c.start!=c.end:self.check_transform(positions[c.start],positions[c.end],c.radius)


class IntegrationTests(unittest.TestCase):
    def test_native_probe_cases_include_captured_source_witness(self):
        import importlib.util
        from upper_phrase import build_clip
        path=ROOT/'tests/blender_primitive_transforms.py'
        spec=importlib.util.spec_from_file_location('native_probe_contract',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        cases=module.probe_cases(build_clip(10,'varied'))
        self.assertEqual(len(cases),39)
        self.assertEqual(cases[0][1:],(FAIL_A,FAIL_B))
        self.assertEqual(len({c[0] for c in cases}),39)

    def test_both_export_paths_still_use_shared_setter(self):
        render=ast.parse((ROOT/'src/render_scene.py').read_text())
        setter=next(n for n in render.body if isinstance(n,ast.FunctionDef) and n.name=='set_actor')
        calls=[n.func.id for n in ast.walk(setter) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
        self.assertIn('cylinder_transform',calls)
        self.assertNotIn('to_track_quat',ast.unparse(setter))
        export=(ROOT/'src/inspection_scene.py').read_text()
        self.assertIn('set_actor(actors[pid], positions, surface, capsules)',export)

    def test_one_micrometre_audit_not_relaxed(self):
        text=(ROOT/'src/render_scene.py').read_text()
        self.assertIn('value > 1e-6',text)
        self.assertIn('GEOMETRY_TOLERANCE_M = 1e-6',(ROOT/'src/inspection_scene.py').read_text())

    def test_reopened_scene_audit_never_reapplies_truth(self):
        tree=ast.parse((ROOT/'src/inspection_scene.py').read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_loaded')
        text=ast.unparse(function)
        self.assertNotIn('set_actor(',text)
        self.assertIn('audit_actor(',text)
        self.assertIn('Readback frame=',text)


if __name__=='__main__':unittest.main(verbosity=2)
