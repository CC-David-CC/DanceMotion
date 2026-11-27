"""Read-only verification of scheduled camera capture; optional create-only return ZIP."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
sys.path.insert(0,str(Path(__file__).resolve().parent))
import capture_core as core


def run(args):
    root=Path(args.project).expanduser().resolve();name=core.output_name(args.output_name)
    source=core.safe_path(root,f'data/{name}/annotations.json')
    raw=source.read_bytes();manifest=core.strict_json(raw)
    frames=manifest.get('selected_source_frames')
    core.validate_selection(frames)
    schedule_file=manifest.get('schedule_file')
    bundle=core.bind_inputs(root,manifest.get('inspection_report'),
                           tuple(frames) if schedule_file is None else None,schedule_file=schedule_file,
                           lighting_request_file=manifest.get('lighting_request_file'),camera_request_file=manifest.get('camera_request_file'))
    result=core.verify_annotations(root,manifest,bundle)
    preview=manifest.get('preview',{})
    core.require(preview.get('path')==f'renders/{name}/index.html','Unexpected preview location')
    preview_path=core.safe_path(root,preview['path'])
    expected_preview=core.preview_html(manifest)
    core.require(preview_path.read_bytes()==expected_preview and core.sha_bytes(expected_preview)==preview.get('sha256'),
                 'Preview differs from verified image/annotation mapping')
    core.require(core.sha_file(source)==core.sha_bytes(raw),'Annotations changed during verification')
    result.update({'annotations_file':str(source.relative_to(root)),'annotations_sha256':core.sha_bytes(raw),
                   'preview':preview,'native_geometry_audits':manifest['native_checks']['frame_geometry'],
                   'reverification_scope':'Original source/calibration labels and image files recomputed; native witnesses checked, not rerendered'})
    report_path=source.parent/'report.json'
    core.require(not report_path.exists(),'Report exists; refusing overwrite')
    archive_path=core.safe_path(root,f'data/{name}_return.zip',must_exist=False)
    if args.bundle:core.require(not archive_path.exists(),'Return archive exists; refusing overwrite')
    core.publish(report_path,result)
    print(result['status'],flush=True)
    print(f'Images: {result["images"]} | Joint projections: {result["image_joint_projection_checks"]} | Unique 3D joints: {result["unique_3d_joint_positions"]}',flush=True)
    print(f'Maximum native projection discrepancy: {result["maximum_native_projection_error_px"]:.9g} px',flush=True)
    print('Report: '+str(report_path),flush=True)
    if args.bundle:
        paths=[source,report_path,preview_path]+[core.safe_path(root,row['path']) for row in manifest['images']]
        if schedule_file is not None:paths.append(core.safe_path(root,schedule_file))
        if manifest.get('lighting_request_file') is not None:
            paths.append(core.safe_path(root,manifest['lighting_request_file']))
        if manifest.get('camera_request_file') is not None:
            paths.append(core.safe_path(root,manifest['camera_request_file']))
        # Preserve project-relative paths, including relative HTML->PNG links.
        with ZipFile(archive_path,'x',compression=ZIP_DEFLATED) as z:
            for path in paths:z.write(path,path.relative_to(root).as_posix())
        expected={str(path.relative_to(root)):core.sha_file(path) for path in paths}
        for row in manifest['images']:
            core.require(expected[row['path']]==row['file']['sha256'],'PNG changed while bundling')
        core.require(expected[str(source.relative_to(root))]==core.sha_bytes(raw),'Annotations changed while bundling')
        with ZipFile(archive_path) as z:
            core.require(z.testzip() is None and set(z.namelist())==set(expected) and len(z.namelist())==len(paths),
                         'Return archive failed integrity check')
            core.require(all(core.sha_bytes(z.read(rel))==digest for rel,digest in expected.items()),
                         'Return archive content digest mismatch')
        print('CAPTURE_RETURN_PACKAGE_CREATED '+str(archive_path),flush=True)
    print('Geometric labels only. Visibility and learned perception remain unmeasured.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',default='.')
    p.add_argument('--output-name',default='capture_step40')
    p.add_argument('--bundle',action='store_true')
    run(p.parse_args())


if __name__=='__main__':
    try:main()
    except Exception as error:
        print('STEP40_VERIFY_STOP: '+str(error),flush=True)
        raise
