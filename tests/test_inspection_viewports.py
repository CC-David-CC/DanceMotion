"""Viewport contract and non-rebuilding recovery tests. No native Blender execution."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import inspection_scene as mod
from inspection_scene import (
    SCHEMA, configure_viewports, apply_viewport_mode, verify_viewports,
    verify_saved_viewport_preference, read_saved_inspection_metadata,
    existing_scene_path, file_sha256,
)
from view_inspection import activate


class Scene(dict):
    pass


def fake_bpy():
    shading = NS(type="SOLID", use_scene_lights_render=False,
                 use_scene_world_render=False, render_pass="AO")
    area = NS(type="VIEW_3D", spaces=NS(active=NS(shading=shading)))
    scene = Scene(dancemotion_inspection_schema=SCHEMA)
    scene.camera = NS(name="inspection_camera")
    scene.frame_current = 37
    scene.frame_subframe = 0.0
    scene.objects = [NS(name="body", matrix_world=[[1.,0.,0.,3.],[0.,1.,0.,2.],
                                                  [0.,0.,1.,1.],[0.,0.,0.,1.]])]
    return NS(context=NS(scene=scene),
              data=NS(screens=[NS(name="Layout", areas=[area, NS(type="CONSOLE")])]))


def metadata_fixture():
    signature = {
        "resolution": [1280, 720],
        "matrix_world": [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]],
        "type": "PERSP", "ortho_scale": 6., "lens": 20.,
        "sensor_fit": "HORIZONTAL", "sensor_width": 36., "sensor_height": 20.25,
        "shift": [0.,0.], "clip": [.05,100.],
    }
    scene = Scene(dancemotion_inspection_schema=SCHEMA,
                  source_manifest="data/phrase.json", source_sha256="a"*64,
                  sample_frames_json="[1,2]",
                  capture_cameras_json=json.dumps({"room_NE": signature}))
    scene.render = NS(fps=24, fps_base=1.0)
    scene.frame_start = 1
    scene.frame_end = 2
    plan = {"frames": [1,2], "fps": 24, "camera_names": ["room_NE"],
            "ids": ["dancer_001"], "person_states": 2}
    return scene, plan


class ViewportBoundaryTests(unittest.TestCase):
    def test_loader_normalization_is_not_a_geometry_failure(self):
        bpy = fake_bpy()
        configure_viewports(bpy, "rendered")
        # Blender 5.0.1's file reader performs this exact normalization.
        bpy.data.screens[0].areas[0].spaces.active.shading.type = "SOLID"
        report = verify_saved_viewport_preference(bpy, "rendered")
        self.assertFalse(report["live_mode_verified"])
        self.assertEqual(report["loaded_viewports"][0]["loaded_mode"], "SOLID")
        with self.assertRaises(RuntimeError):
            verify_viewports(bpy, "rendered")  # Strict LIVE assertion still rejects.
        apply_viewport_mode(bpy, "rendered")
        self.assertEqual(verify_viewports(bpy, "rendered")["requested_mode"], "RENDERED")

    def test_persisted_request_still_required(self):
        bpy = fake_bpy()
        configure_viewports(bpy, "rendered")
        for wrong in ("SOLID", None, "WIREFRAME"):
            bpy.context.scene["inspection_viewport_shading"] = wrong
            with self.subTest(wrong=wrong), self.assertRaises(RuntimeError):
                verify_saved_viewport_preference(bpy, "rendered")

    def test_persisted_lighting_controls_still_required(self):
        for field, wrong in (("use_scene_lights_render",False),
                             ("use_scene_world_render",False),("render_pass","AO")):
            bpy = fake_bpy()
            configure_viewports(bpy, "rendered")
            setattr(bpy.data.screens[0].areas[0].spaces.active.shading, field, wrong)
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                verify_saved_viewport_preference(bpy, "rendered")

    def test_readback_preference_check_does_not_repair_mode(self):
        bpy = fake_bpy()
        configure_viewports(bpy, "rendered")
        shading = bpy.data.screens[0].areas[0].spaces.active.shading
        shading.type = "SOLID"
        before = copy.deepcopy(vars(shading))
        scene_before = copy.deepcopy(dict(bpy.context.scene))
        verify_saved_viewport_preference(bpy, "rendered")
        self.assertEqual(vars(shading), before)
        self.assertEqual(dict(bpy.context.scene), scene_before)

    def test_runtime_application_does_not_rewrite_persistent_request(self):
        bpy = fake_bpy()
        configure_viewports(bpy, "rendered")
        apply_viewport_mode(bpy, "solid")
        self.assertEqual(bpy.context.scene["inspection_viewport_shading"], "RENDERED")
        self.assertEqual(bpy.data.screens[0].areas[0].spaces.active.shading.type, "SOLID")

    def test_missing_view_and_invalid_modes_rejected(self):
        for function in (apply_viewport_mode, configure_viewports, verify_viewports,
                         verify_saved_viewport_preference):
            bpy = fake_bpy()
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(bpy, "studio")
            configure_viewports(bpy, "rendered")
            bpy.data.screens = []
            with self.subTest(function=function.__name__), self.assertRaises(RuntimeError):
                function(bpy, "rendered")

    def test_all_spaces_checked_in_all_screens(self):
        bpy = fake_bpy()
        other = copy.deepcopy(bpy.data.screens[0])
        other.name = "Other"
        bpy.data.screens.append(other)
        self.assertEqual(configure_viewports(bpy, "rendered"), 2)
        other.areas[0].spaces.active.shading.use_scene_world_render = False
        with self.assertRaises(RuntimeError):
            verify_saved_viewport_preference(bpy, "rendered")

    def test_explicit_viewer_keeps_objects_clock_and_camera(self):
        bpy = fake_bpy()
        configure_viewports(bpy, "rendered")
        bpy.data.screens[0].areas[0].spaces.active.shading.type = "SOLID"
        before = copy.deepcopy(bpy.context.scene.objects)
        result = activate(bpy)
        self.assertTrue(result["object_transforms_and_time_unchanged"])
        self.assertEqual(result["requested_mode"], "RENDERED")
        self.assertEqual(bpy.context.scene.objects, before)
        self.assertEqual(bpy.context.scene.frame_current, 37)

    def test_viewer_rejects_wrong_scene_camera_or_missing_preference(self):
        for corruption in ("schema", "camera", "mode"):
            bpy = fake_bpy()
            configure_viewports(bpy, "rendered")
            if corruption == "schema":
                bpy.context.scene["dancemotion_inspection_schema"] = "other"
            elif corruption == "camera":
                bpy.context.scene.camera.name = "room_NE"
            else:
                bpy.context.scene.pop("inspection_viewport_shading")
            with self.subTest(corruption=corruption), self.assertRaises(RuntimeError):
                activate(bpy)


class RecoveryMetadataTests(unittest.TestCase):
    def validate(self, scene, plan):
        return read_saved_inspection_metadata(scene, plan, "data/phrase.json", "a"*64, True)

    def test_valid_metadata_and_no_mutation(self):
        scene, plan = metadata_fixture()
        before = copy.deepcopy(scene)
        self.assertEqual(set(self.validate(scene, plan)), {"room_NE"})
        self.assertEqual(scene, before)

    def test_provenance_mismatches_rejected(self):
        for field in ("dancemotion_inspection_schema","source_manifest","source_sha256"):
            scene, plan = metadata_fixture()
            scene[field] = "incorrect"
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                self.validate(scene,plan)

    def test_clock_frames_and_sample_metadata_must_match(self):
        for key, value in (("fps",25),("fps_base",1.001),
                           ("frame_start",0),("frame_end",3),
                           ("sample_frames_json","[1,3]"),
                           ("sample_frames_json","[true,2]")):
            scene, plan = metadata_fixture()
            if key.startswith("sample_"): scene[key]=value
            elif key in ("fps","fps_base"): setattr(scene.render,key,value)
            else: setattr(scene,key,value)
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.validate(scene,plan)

    def test_camera_metadata_malformed_and_nonfinite_rejected(self):
        for key, value in (("type","ORTHO"),("sensor_fit","VERTICAL"),
                           ("resolution",[True,720]),("lens",float("nan")),
                           ("matrix_world",[[0,0,0,float("inf")]]*4),
                           ("shift",[0,float("nan")]),("clip",[100,0.05])):
            scene, plan = metadata_fixture()
            cams = json.loads(scene["capture_cameras_json"])
            cams["room_NE"][key]=value
            scene["capture_cameras_json"]=json.dumps(cams)
            with self.subTest(key=key), self.assertRaises((ValueError,RuntimeError)):
                self.validate(scene,plan)

    def test_camera_set_missing_and_extra_fields_rejected(self):
        for change in ("missing", "inspector", "extra_field", "invalid_json"):
            scene, plan = metadata_fixture()
            cams = json.loads(scene["capture_cameras_json"])
            if change == "missing": cams = {}
            if change == "inspector": cams["inspection_camera"] = cams["room_NE"]
            if change == "extra_field": cams["room_NE"]["unexpected"] = 1
            scene["capture_cameras_json"] = "broken" if change == "invalid_json" else json.dumps(cams)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.validate(scene,plan)

    def test_path_and_file_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/"scenes").mkdir()
            file=root/"scenes/a.blend";file.write_bytes(b"test")
            self.assertEqual(existing_scene_path(root,Path("scenes/a.blend")),file)
            self.assertEqual(file_sha256(file),hashlib.sha256(b"test").hexdigest())
            for bad in ("data/a.blend","scenes/a.txt","../a.blend","scenes/missing.blend"):
                with self.subTest(bad=bad),self.assertRaises(ValueError):
                    existing_scene_path(root,Path(bad))
            (root/"scenes/link.blend").symlink_to(file)
            with self.assertRaises(ValueError): existing_scene_path(root,Path("scenes/link.blend"))
            with self.assertRaises(ValueError): existing_scene_path(root,Path("/outside/a.blend"))


class ArchitectureTests(unittest.TestCase):
    def test_recovery_branch_never_bakes_builds_or_saves(self):
        tree=ast.parse((ROOT/"src/inspection_scene.py").read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
        branch=next(n for n in ast.walk(main) if isinstance(n,ast.If)
                    and ast.unparse(n.test)=="args.verify_existing")
        text="\n".join(ast.unparse(n) for n in branch.body)
        for forbidden in ("bake_samples(", "build_scene(", "save_as_mainfile(",
                          "configure_viewports(", "apply_viewport_mode("):
            self.assertNotIn(forbidden,text)
        self.assertIn("open_mainfile(",text)
        self.assertIn("use_scripts=False",text)
        self.assertIn("read_saved_inspection_metadata(",text)

    def test_live_view_is_not_claimed_by_headless_export(self):
        tree=ast.parse((ROOT/"src/inspection_scene.py").read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
        text=ast.unparse(main)
        self.assertIn("verify_saved_viewport_preference(",text)
        self.assertNotIn("verify_viewports(",text)
        self.assertIn("verify_loaded(",text)
        self.assertIn("verify_stage_loaded(",text)
        self.assertIn("after_sha != before_sha",text)

    def test_viewer_has_no_save_or_autoexecution_hooks(self):
        text=(ROOT/"src/view_inspection.py").read_text()
        tree=ast.parse(text)
        calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
        for forbidden in ("bpy.ops.wm.save_as_mainfile", "bpy.ops.wm.open_mainfile",
                          "bpy.app.handlers.load_post.append"):
            self.assertNotIn(forbidden,calls)
        self.assertNotIn("frame_change",text)

    def test_original_geometry_audit_tolerance_preserved(self):
        self.assertEqual(mod.GEOMETRY_TOLERANCE_M,1e-6)
        self.assertIn("value > 1e-6",(ROOT/"src/render_scene.py").read_text())


class RecoveryOrchestrationTests(unittest.TestCase):
    """Mock native calls only; this exercises control flow and actual file I/O."""
    def run_case(self, failure=None):
        from contextlib import ExitStack, redirect_stdout
        import io
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/"data").mkdir();(root/"scenes").mkdir()
            source=root/"data/phrase.json"
            raw=json.dumps({"stage":{},"frames":[]}).encode()
            source.write_bytes(raw)
            digest=hashlib.sha256(raw).hexdigest()
            blend=root/"scenes/failed.blend";blend.write_bytes(b"MOCK NOT BLENDER")
            report=root/"data/rechecked_report.json"
            scene,plan=metadata_fixture()
            scene["source_sha256"]=digest
            bpy=fake_bpy()
            bpy.context.scene=scene
            bpy.app=NS(version_string="MOCK NOT BLENDER")
            configure_viewports(bpy,"rendered")
            bpy.data.screens[0].areas[0].spaces.active.shading.type="SOLID"
            load=Mock()
            bpy.ops=NS(wm=NS(open_mainfile=load))
            build=Mock(side_effect=AssertionError("Recovery must not rebuild"))
            def write_json(path,value):
                with path.open("x") as stream: json.dump(value,stream)
            renderer=NS(build_scene=build,owned_path=lambda relative:root/relative,
                        write_json=write_json)
            audit=Mock(return_value={"geometry_audit":{"body_primitives_checked":1}})
            stage=Mock(return_value={"status":"MOCK_NOT_NATIVE"})
            if failure=="geometry": audit.side_effect=RuntimeError("injected geometry failure")
            if failure=="stage": stage.side_effect=RuntimeError("injected stage failure")
            if failure=="preference": scene["inspection_viewport_shading"]="SOLID"
            if failure=="blend_changed":
                def change(*_):
                    blend.write_bytes(b"concurrent modification")
                    return {"geometry_audit":{}}
                audit.side_effect=change
            if failure=="source_changed":
                def change(*_):
                    source.write_bytes(raw+b" ")
                    return {"status":"MOCK_NOT_NATIVE"}
                stage.side_effect=change
            if failure=="occupied_report": report.write_text("existing")
            with ExitStack() as stack:
                stack.enter_context(patch.object(mod,"ROOT",root))
                stack.enter_context(patch.object(mod,"plan_scene",return_value=plan))
                stack.enter_context(patch.object(mod,"verify_loaded",audit))
                stack.enter_context(patch.dict(sys.modules, {
                    "bpy":bpy, "render_scene":renderer,
                    "box_stage":NS(analyze_clip=lambda clip:{"status":"MOCK"}),
                    "stage_scene":NS(verify_stage_loaded=stage),
                }))
                stack.enter_context(patch.object(sys,"argv",[
                    "blender","--",str(source),"--verify-existing","scenes/failed.blend",
                    "--output-name","rechecked","--viewport-shading","rendered"]))
                stack.enter_context(redirect_stdout(io.StringIO()))
                if failure:
                    with self.assertRaises((RuntimeError,ValueError)):
                        mod.main()
                else:
                    mod.main()
            build.assert_not_called()
            if failure=="occupied_report":
                self.assertEqual(report.read_text(),"existing")
                load.assert_not_called()
            elif failure:
                self.assertFalse(report.exists())
            else:
                result=json.loads(report.read_text())
                self.assertFalse(result["animation_rebuilt"])
                self.assertEqual(result["verification_run"],"existing_native_readback")
                self.assertTrue(result["native_file_unchanged_during_readback"])
                self.assertFalse(result["viewport_preferences"]["live_mode_verified"])
                audit.assert_called_once();stage.assert_called_once()
                load.assert_called_once_with(filepath=str(blend),load_ui=True,use_scripts=False)
            if failure!="blend_changed":
                self.assertEqual(blend.read_bytes(),b"MOCK NOT BLENDER")
            if failure!="source_changed":
                self.assertEqual(source.read_bytes(),raw)

    def test_recheck_reuses_file_and_publishes_after_all_checks(self):
        self.run_case()

    def test_geometry_failure_prevents_report(self):
        self.run_case("geometry")

    def test_stage_failure_prevents_report(self):
        self.run_case("stage")

    def test_wrong_preference_prevents_report(self):
        self.run_case("preference")

    def test_concurrently_changed_file_prevents_report(self):
        self.run_case("blend_changed")

    def test_concurrently_changed_source_prevents_report(self):
        self.run_case("source_changed")

    def test_occupied_report_not_overwritten(self):
        self.run_case("occupied_report")

    def test_fresh_export_still_builds_once_then_checks_saved_data(self):
        from contextlib import ExitStack, redirect_stdout
        import io
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/"data").mkdir();(root/"scenes").mkdir()
            source=root/"data/phrase.json"
            raw=json.dumps({"stage":{},"frames":[]}).encode();source.write_bytes(raw)
            sha=hashlib.sha256(raw).hexdigest()
            scene,plan=metadata_fixture();scene["source_sha256"]=sha
            fixed=json.loads(scene["capture_cameras_json"])
            scene.frame_set=lambda n: None
            bpy=fake_bpy();bpy.context.scene=scene
            bpy.context.view_layer=NS(update=lambda:None)
            bpy.app=NS(version_string="MOCK NOT BLENDER")
            bpy.data.texts=NS(new=lambda name:NS(write=lambda text:None))
            built={"scene":scene,"cameras":{"room_NE":(NS(),[1280,720])}}
            build=Mock(return_value=built);bake=Mock(return_value=([0,0,0],[1,1,1]))
            inspector=Mock()
            def save(filepath,check_existing):
                pathlib_path=Path(filepath)
                with pathlib_path.open("xb") as stream:stream.write(b"MOCK EXPORT")
            def reopen(**kwargs):
                bpy.data.screens[0].areas[0].spaces.active.shading.type="SOLID"
            bpy.ops=NS(wm=NS(save_as_mainfile=Mock(side_effect=save),
                            open_mainfile=Mock(side_effect=reopen)))
            def write_json(path,value):
                with path.open("x") as stream:json.dump(value,stream)
            renderer=NS(build_scene=build,owned_path=lambda relative:root/relative,
                        write_json=write_json)
            audit=Mock(return_value={"geometry_audit":{}})
            stage=Mock(return_value={"status":"MOCK_NOT_NATIVE"})
            with ExitStack() as stack:
                for attr,value in (("ROOT",root),("plan_scene",Mock(return_value=plan)),
                                   ("verify_loaded",audit),("bake_samples",bake),
                                   ("add_inspector",inspector),
                                   ("signature",Mock(return_value=fixed["room_NE"]))):
                    stack.enter_context(patch.object(mod,attr,value))
                stack.enter_context(patch.dict(sys.modules,{
                    "bpy":bpy,"render_scene":renderer,
                    "box_stage":NS(analyze_clip=lambda clip:{"status":"MOCK"}),
                    "stage_scene":NS(verify_stage_loaded=stage)}))
                stack.enter_context(patch.object(sys,"argv",["blender","--",str(source),
                    "--output-name","fresh","--viewport-shading","rendered"]))
                stack.enter_context(redirect_stdout(io.StringIO()))
                mod.main()
            build.assert_called_once();bake.assert_called_once()
            inspector.assert_called_once();audit.assert_called_once();stage.assert_called_once()
            bpy.ops.wm.save_as_mainfile.assert_called_once()
            result=json.loads((root/"data/fresh_report.json").read_text())
            self.assertTrue(result["animation_rebuilt"])
            self.assertEqual(result["verification_run"],"export_and_readback")
            self.assertFalse(result["viewport_preferences"]["live_mode_verified"])
            self.assertEqual((root/"scenes/fresh.blend").read_bytes(),b"MOCK EXPORT")
            self.assertEqual(source.read_bytes(),raw)


if __name__=="__main__":
    unittest.main(verbosity=2)
