"""Verify source and image bindings without opening or substituting native files."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from dm68_common import *


class RefuseNative:
    def find_spec(self, fullname, *args):
        if fullname in ('bpy', 'mujoco') or fullname.startswith(('bpy.', 'mujoco.')):
            raise ValueError('This preflight must not load a native engine')


def run(root, output):
    sys.meta_path.insert(0, RefuseNative())
    package_check(HERE)
    modules = bind_modules(root)
    plan = build_plan(root, modules)
    sources = check_imported_sources(root)
    publish(output, {
        'schema': 'dancemotion.step68.source_preflight.v1',
        'status': 'STEP68_SOURCE_PREFLIGHT_VERIFIED',
        'plan_sha256': digest(encoded(plan)),
        'input_files_checked': len(checkpoint()['files']), 'scientific_source_sha256': sources,
        'cases': [{'name': c['name'], 'source_frames': c['source_frames'],
                   'timestamps_seconds': c['timestamps_seconds'], 'lineage_tokens': c['lineage_tokens'],
                   'counts': c['counts']} for c in plan['cases']],
        'native_file_hash_receipts': checkpoint()['native_files'],
        'native_blend_bytes_checked_here': False, 'native_measurements_performed': False,
        'new_images': 0, 'simulation_steps': 0,
        'scope': 'Actual canonical reconstruction, original PNG bytes and five-view identities. Native files are required on the user machine and are never substituted by this preflight.',
    })
    print('STEP68_SOURCE_PREFLIGHT_VERIFIED images_reused=60 new_images=0 native_measurements=0', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists() and not args.output.is_symlink()
            and not args.output.resolve().is_relative_to(HERE), 'Use a new preflight output outside the package')
    run(args.project.resolve(), args.output)
