"""Native regression for persisted viewing intent versus live viewport state.

Runs in an isolated factory scene, writes one report, never opens a project
animation, and leaves no permanent .blend. No images or GPU acceptance claimed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from inspection_scene import (
    SCHEMA, configure_viewports, verify_viewports,
    verify_saved_viewport_preference, file_sha256,
)
from view_inspection import activate


def must_reject(function, label):
    try:
        function()
    except RuntimeError:
        return True
    raise RuntimeError("Negative control was not rejected: "+label)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",default="step33_viewport_probe_report")
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    import bpy
    from scene_contract import require_name
    from render_scene import owned_path, write_json
    name=require_name(args.report,"Report name")
    report=owned_path(Path("data")/(name+".json"))
    if report.exists(): raise RuntimeError(f"Refusing occupied report: {report}")
    if not bpy.app.background:
        raise RuntimeError("Run this isolated probe with --factory-startup -b")
    scene=bpy.context.scene
    if scene.camera is None: raise RuntimeError("Factory scene must contain a camera")
    scene.camera.name="inspection_camera"
    scene["dancemotion_inspection_schema"]=SCHEMA
    scene.frame_set(37)
    count=configure_viewports(bpy,"rendered")
    direct=verify_viewports(bpy,"rendered")
    started=time.perf_counter()
    report.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="viewport-probe-",dir=report.parent) as directory:
        path=Path(directory)/"probe.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path),check_existing=False)
        before=file_sha256(path)
        del scene
        bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=True,use_scripts=False)
        saved=verify_saved_viewport_preference(bpy,"rendered")
        modes=[r["loaded_mode"] for r in saved["loaded_viewports"]]
        print("VIEWPORT_PROBE_LOADED_MODES", modes, flush=True)
        normalized=all(m=="SOLID" for m in modes)
        if bpy.app.version[:3]==(5,0,1) and not normalized:
            raise RuntimeError("Blender 5.0.1 did not reproduce documented load normalization")
        # A live-mode claim must fail whenever the loader has reset the mode.
        strict_rejected=None
        if any(m!="RENDERED" for m in modes):
            strict_rejected=must_reject(lambda:verify_viewports(bpy,"rendered"),
                                        "Solid is not live Rendered")
        live=activate(bpy)
        first=next(area.spaces.active.shading for screen in bpy.data.screens
                   for area in screen.areas if area.type=="VIEW_3D")
        first.use_scene_world_render=False
        flags_rejected=must_reject(lambda:verify_saved_viewport_preference(bpy,"rendered"),
                                  "changed scene World control")
        first.use_scene_world_render=True
        bpy.context.scene["inspection_viewport_shading"]="SOLID"
        preference_rejected=must_reject(
            lambda:verify_saved_viewport_preference(bpy,"rendered"),"changed saved request")
        bpy.context.scene["inspection_viewport_shading"]="RENDERED"
        verify_viewports(bpy,"rendered")
        if file_sha256(path)!=before:
            raise RuntimeError("Live view activation changed the file bytes")
        result={
            "status":"VIEWPORT_BOUNDARY_NATIVE_VERIFIED",
            "blender_version":bpy.app.version_string,
            "direct_live_settings":direct,
            "saved_preference":saved,
            "normalized_rendered_to_solid":normalized,
            "false_live_rendered_claim_rejected":strict_rejected,
            "explicit_live_settings":live,
            "changed_world_control_rejected":flags_rejected,
            "changed_preference_rejected":preference_rejected,
            "native_file_unchanged":True,
            "elapsed_seconds":time.perf_counter()-started,
            "limitations":["Native RNA/file-load probe only, not visual rendering or GUI playback",
                           "Temporary factory scene, not full dancer geometry verification"],
        }
    write_json(report,result)
    print("VIEWPORT_BOUNDARY_NATIVE_VERIFIED",flush=True)
    print("Report:",report,flush=True)


if __name__=="__main__": main()
