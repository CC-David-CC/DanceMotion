"""Cold source/geometry qualification without importing a native engine."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from dm67_common import *


class RefuseNativeImports:
    def find_spec(self, fullname, *args):
        if fullname in ('bpy', 'mujoco') or fullname.startswith(('bpy.', 'mujoco.')):
            raise ValueError('Preflight must not import a native engine')


def run(root, output):
    sys.meta_path.insert(0, RefuseNativeImports())
    package_check(HERE)
    recheck(root, expected_files(True))
    modules = bind_modules(root)
    plan, compiled = build_plan(root, modules)
    # One immutable legacy clip must still reconstruct exactly after migration.
    old = read(root, 'data/physics_step52.json')
    legacy_receipt = modules['recorded_motion'].validate_recorded_clip(old, root)
    native = read(root, BASE_INSPECTION)
    require(legacy_receipt == native['recorded_motion'], 'Historical recording receipt changed')
    old_tokens = sorted({token for item in old['motion']['recordings'].values()
                         for token in ('recording:' + item['canonical_sha256'],
                                       'experiment:' + item['source_report_sha256'])})
    require(modules['recorded_motion'].source_lineage_tokens(old['motion']['recordings']) == old_tokens,
            'Historical source lineage changed')
    checks = check_imported_sources(root, expected_files(True))
    recheck(root, expected_files(True))
    publish(output, {
        'schema': 'dancemotion.step67.source_preflight.v1',
        'status': 'STEP67_SOURCE_PREFLIGHT_VERIFIED',
        'plan_sha256': digest(encoded(plan)), 'cases': [{
            'name': case['name'], 'frames': case['selected_source_frames'],
            'exact_timestamps': case['selected_timestamps_seconds'],
            'lineage_tokens': case['lineage_tokens'],
            'source_geometry': case['full_source_geometry'],
            'camera_path_geometry': case['moving_camera_path_geometry'],
        } for case in plan['cases']],
        'legacy_clip_and_receipt_unchanged': True,
        'legacy_lineage_tokens_unchanged': True,
        'scientific_source_sha256': checks,
        'simulation_steps': 0, 'renders': 0,
        'scope': 'Actual canonical import, preserved legacy serialization, saved-state geometry, and sampled camera bounds. Native Blender execution remains pending.',
    })
    print('STEP67_SOURCE_PREFLIGHT_VERIFIED native_steps=0 renders=0', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.resolve().is_relative_to(HERE), 'Preflight output must be outside the package')
    require(not args.output.exists() and not args.output.is_symlink(), 'Preflight output already exists')
    run(args.project.resolve(), args.output)
