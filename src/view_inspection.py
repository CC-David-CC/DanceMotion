"""Explicit live-view activation for an already loaded DanceMotion inspection file.

From the project root:
  blender --disable-autoexec scenes/<file>.blend --python src/view_inspection.py

No file is saved. No scene is rebuilt. This script is not embedded in the .blend
and installs no automatic handler. Its success marker concerns live RNA settings,
not geometry acceptance, actual viewport pixels, or playback performance.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from inspection_scene import (
    SCHEMA, INSPECTOR, apply_viewport_mode, verify_viewports,
)


def activate(bpy):
    scene = bpy.context.scene
    if scene.get("dancemotion_inspection_schema") != SCHEMA:
        raise RuntimeError("Loaded file is not a DanceMotion inspection export")
    mode = scene.get("inspection_viewport_shading")
    if mode not in ("SOLID", "RENDERED"):
        raise RuntimeError("Loaded scene has no valid inspection viewing preference")
    if scene.camera is None or scene.camera.name != INSPECTOR:
        raise RuntimeError("The independent inspection camera is not active")
    before = {o.name: [list(row) for row in o.matrix_world] for o in scene.objects}
    clock = (scene.frame_current, scene.frame_subframe)
    camera_name = scene.camera.name
    apply_viewport_mode(bpy, mode.lower())
    result = verify_viewports(bpy, mode.lower())
    after = {o.name: [list(row) for row in o.matrix_world] for o in scene.objects}
    if before != after or clock != (scene.frame_current, scene.frame_subframe):
        raise RuntimeError("Applying the viewport mode changed scene transforms or time")
    if scene.camera.name != camera_name:
        raise RuntimeError("Applying the viewport mode changed the active camera")
    result["object_transforms_and_time_unchanged"] = True
    return result


def main():
    import bpy
    if bpy.app.background:
        raise RuntimeError("This launcher is for interactive Blender; omit -b")
    if not bpy.data.filepath:
        raise RuntimeError("Load the inspection .blend before --python src/view_inspection.py")
    result = activate(bpy)
    print("INSPECTION_VIEWPORT_READY " + result["requested_mode"], flush=True)
    print("Live 3D spaces checked:", result["live_viewports_checked"], flush=True)
    print("Session only: no file saved. Playback speed and visual quality remain operator checks.", flush=True)


if __name__ == "__main__":
    main()
