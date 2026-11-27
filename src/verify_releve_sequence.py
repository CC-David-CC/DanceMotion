"""Verify the anchored releve fixture using the shared scene verifier."""

import argparse
import json
from pathlib import Path

from make_releve_sequence import analyze_clip, _write_json
from verify_scene_observations import verify_scene_observations, _inside, _require

ROOT = Path(__file__).resolve().parents[1]


def verify_observations(clip, data, root):
    """Preserve the exact releve acceptance conditions and report interface."""
    math_report = analyze_clip(clip)
    report = verify_scene_observations(clip, data, root)
    report.update({
        "schema": "dancemotion.releve_observation_report.v1",
        "status": "RELEVE_SEQUENCE_VERIFIED" if report["complete_sequence"] else "RELEVE_SMOKE_VERIFIED",
        "source_motion_analysis": math_report,
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", nargs="?", type=Path,
                        default=ROOT / "data" / "releve_smoke_observations.json")
    parser.add_argument("--report", type=Path, help="Default: replace _observations with _report beside the observations")
    args = parser.parse_args()
    try:
        observations = args.observations.resolve()
        _require(observations.is_relative_to(ROOT), "Observation file must be inside this project")
        data = json.loads(observations.read_text())
        source = _inside(data.get("source_manifest"), ROOT, "Source manifest")
        clip = json.loads(source.read_text())
        report = verify_observations(clip, data, ROOT)
        stem = observations.stem.removesuffix("_observations")
        destination = (args.report or observations.with_name(stem + "_report.json")).resolve()
        _require(destination.is_relative_to(ROOT / "data"), "Report must be inside project data/")
        _require(destination not in (observations, source), "Report must not overwrite source or observations")
        _write_json(destination, report)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"RELEVE_VERIFICATION_FAILED: {error}\n")
    print(report["status"])
    print("Source frames:", report["source_frame_count"], "Rendered frames:", report["rendered_frame_count"])
    print("Images:", report["image_count"], "Independent projections:", report["projections_checked"])
    print("Maximum reprojection error (pixels):", report["maximum_projection_error_px"])
    print("Minimum active-surface clearance (m):", report["minimum_active_surface_clearance_m"])
    print("Maximum material-anchor drift in full source (m):",
          report["source_motion_analysis"]["maximum_material_anchor_drift_m"])
    for name, coverage in report["camera_coverage"].items():
        print(f"Framing {name}: bounds_px="
              f"{tuple(round(x, 3) for x in coverage['bounds_pixels'])} "
              f"minimum_margin={100 * coverage['minimum_normalized_margin']:.2f}% "
              f"target_checks={coverage['target_checks']}")
    print("Blender geometry audit:", report["geometry_audit_recorded_by_blender"])
    if report["render_seconds_recorded_by_blender"] is not None:
        print("Recorded render seconds:", report["render_seconds_recorded_by_blender"])
    print("Report:", destination)
    print("Local playback remains a separate operator check.")


if __name__ == "__main__":
    main()
