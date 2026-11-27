"""Native Blender graphics-context and EEVEE runtime check, never dataset data."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import bpy

sys.dont_write_bytecode = True

_platform = None
_platform_error = None


class DM72ContextProbe(bpy.types.RenderEngine):
    """The documented API creates an active GPU context for this callback."""
    bl_idname = "DM72_NATIVE_CONTEXT_PROBE"
    bl_label = "Step72 native graphics context diagnostic"
    bl_use_gpu_context = True

    def render(self, depsgraph):
        global _platform, _platform_error
        try:
            import gpu
            _platform = {
                "vendor": gpu.platform.vendor_get(),
                "renderer": gpu.platform.renderer_get(),
                "version": gpu.platform.version_get(),
                "backend": gpu.platform.backend_type_get(),
                "device_type": gpu.platform.device_type_get(),
                "query_context": "RenderEngine.render with bl_use_gpu_context=True",
            }
            # A valid diagnostic result completes this callback; it is not saved.
            result = self.begin_result(0, 0, 64, 64)
            result.layers[0].passes["Combined"].rect = [[0.0, 0.0, 0.0, 1.0]] * (64 * 64)
            self.end_result(result)
        except BaseException:
            _platform_error = traceback.format_exc()
            raise


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-accelerated", action="store_true")
    args = parser.parse_args(arguments)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "dancemotion.step72.native_render_runtime.v1",
        "scope": "Factory-scene runtime diagnostic only; excluded from all dataset and learning measurements.",
        "required_blender_version": [5, 0, 1],
        "blender_version": bpy.app.version_string,
        "blender_build_hash": bpy.app.build_hash.decode(),
        "blender_build_date": bpy.app.build_date.decode(),
        "background": bpy.app.background,
        "require_accelerated": args.require_accelerated,
        "environment": {k: os.environ.get(k) for k in (
            "LIBGL_ALWAYS_SOFTWARE", "MESA_LOADER_DRIVER_OVERRIDE", "EGL_PLATFORM")},
        "graphics_platform": None,
        "hardware_graphics_established": False,
        "render_completed": False,
        "succeeded": False,
    }
    started = time.monotonic()
    error = None
    try:
        if bpy.app.version != (5, 0, 1) or not bpy.app.background:
            raise RuntimeError("Native probe requires background Blender 5.0.1")
        scene = bpy.context.scene
        scene.render.resolution_x = 64
        scene.render.resolution_y = 64
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.threads_mode = "FIXED"
        scene.render.threads = 2
        scene.render.filepath = str(output / "eevee_probe.png")
        bpy.utils.register_class(DM72ContextProbe)
        try:
            scene.render.engine = DM72ContextProbe.bl_idname
            bpy.ops.render.render(write_still=False)
        finally:
            scene.render.engine = "BLENDER_EEVEE"
            bpy.utils.unregister_class(DM72ContextProbe)
        if _platform_error is not None or _platform is None:
            raise RuntimeError("Native graphics platform query failed: " + str(_platform_error))
        report["graphics_platform"] = _platform
        text = " ".join(str(x) for x in _platform.values()).lower()
        software = _platform["device_type"] == "SOFTWARE" or any(
            marker in text for marker in ("llvmpipe", "softpipe", "software", "swiftshader"))
        known_hardware = _platform["device_type"] in ("NVIDIA", "AMD", "INTEL", "APPLE", "QUALCOMM")
        known_backend = _platform["backend"] in ("OPENGL", "VULKAN", "METAL")
        complete_identity = all(isinstance(_platform[k], str) and _platform[k].strip()
                                for k in ("vendor", "renderer", "version"))
        report["software_renderer_detected"] = software
        report["hardware_graphics_established"] = bool(
            known_hardware and known_backend and complete_identity and not software)
        if args.require_accelerated and not report["hardware_graphics_established"]:
            raise RuntimeError("Hardware graphics acceleration was not established; bulk capture is blocked")
        report["settings"] = {
            "engine": scene.render.engine, "resolution_x": 64, "resolution_y": 64,
            "resolution_percentage": 100, "image_format": "PNG", "color_mode": "RGBA",
            "threads": 2, "view_transform": scene.view_settings.view_transform,
        }
        render_started = time.monotonic()
        bpy.ops.render.render(write_still=True)
        image = Path(scene.render.filepath)
        loaded = bpy.data.images.load(str(image), check_existing=False)
        pixels = list(loaded.pixels)
        rgb = [value for i, value in enumerate(pixels) if i % 4 != 3]
        if list(loaded.size) != [64, 64] or not rgb or not all(math.isfinite(x) for x in rgb):
            raise RuntimeError("Native PNG readback has invalid dimensions or pixel values")
        if max(rgb) - min(rgb) <= 0.01:
            raise RuntimeError("Factory cube render unexpectedly has no useful pixel variation")
        report["image"] = {
            "path": image.name, "bytes": image.stat().st_size,
            "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            "native_readback_dimensions": list(loaded.size),
            "native_rgb_range": [min(rgb), max(rgb)],
        }
        report["render_elapsed_seconds"] = time.monotonic() - render_started
        report["render_completed"] = True
        report["succeeded"] = True
    except BaseException as exc:
        error = exc
        report["error"] = {"type": type(exc).__name__, "message": str(exc),
                           "traceback": traceback.format_exc()}
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        with (output / "report.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    print("STEP72_RENDER_RUNTIME " + json.dumps(report, sort_keys=True), flush=True)
    if error is not None:
        raise RuntimeError("Native render runtime check failed; inspect " + str(output / "report.json")) from error


if __name__ == "__main__":
    main()
