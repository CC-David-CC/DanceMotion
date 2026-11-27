"""Bind the accepted three-condition capture, without changing its annotations."""
from __future__ import annotations
import copy
from pathlib import Path
from dm54_common import *

GEOMETRIC_FIELDS = ('source_manifest', 'inspection_report', 'blend_file', 'source_sample_count',
    'source_fps', 'selected_source_frames', 'camera_order', 'joint_names', 'skeleton_edges',
    'cameras', 'frames', 'recording_instances', 'capture_schedule', 'render_settings')
WITNESS_FIELDS = ('active_camera', 'source_frame', 'frame_subframe', 'camera_signature',
    'scene_snapshot_before', 'scene_snapshot_after', 'projected_joint_pixels')


def compare_captures(manifests):
    require(tuple(manifests) == PROFILES, 'Wrong appearance inventory')
    base = manifests['single_small']
    require(base['selected_source_frames'] == list(FRAMES), 'Wrong selected samples')
    require(len(base['images']) == 12, 'Expected twelve shared camera/time views')
    for profile, m in manifests.items():
        for k in GEOMETRIC_FIELDS:
            require(m.get(k) == base.get(k), 'Lighting variant changed geometric field: '+profile+'/'+k)
        require(len(m['images']) == 12, 'Missing image')
        for a, b in zip(base['images'], m['images']):
            for k in ('source_frame', 'time_seconds', 'camera_id', 'people'):
                require(a[k] == b[k], 'Lighting variant changed image labels: '+k)
            for k in WITNESS_FIELDS:
                require(a['native_witness'][k] == b['native_witness'][k], 'Different native state: '+k)
    return base


def load_accepted_metadata(root):
    """Pure file boundary; no native scene is opened here."""
    expected = strict((HERE/'checkpoint.json').read_bytes())
    recheck(root, expected)
    report = strict(safe(root, 'data/lighting_step53/report.json').read_bytes())
    require(report.get('status') == 'LIGHTING_IMAGE_LABEL_COMPARISON_VERIFIED', 'Step 53 is not complete')
    require(report['conditions'] == list(PROFILES) and report.get('inputs_unchanged') is True,
            'Wrong lighting comparison conditions/integrity')
    manifests = {}
    files = dict(expected)
    for profile, name in zip(PROFILES, CAPTURES):
        rel = f'data/{name}/annotations.json'
        p = safe(root, rel)
        require(report['capture_annotations'][profile] == {'path':rel, 'sha256':sha(p)},
                'Step53 annotation binding changed')
        manifests[profile] = strict(p.read_bytes())
        for im in manifests[profile]['images']:
            require(sha(safe(root, im['path'])) == im['file']['sha256'], 'Original RGB changed')
            files[im['path']] = im['file']['sha256']
    compare_captures(manifests)
    return manifests, report, files


def bind_inputs(root):
    modules = bind_shared(root); c = modules['capture_core']
    manifests, lighting, hashes = load_accepted_metadata(root)
    base = manifests['single_small']
    bundle = c.bind_inputs(root, base['inspection_report'], FRAMES)
    hashes.update(bundle['input_sha256'])
    for profile, m in manifests.items():
        variant = dict(bundle)
        variant['input_sha256'] = dict(bundle['input_sha256'])
        variant['lighting_request_file'] = m.get('lighting_request_file')
        variant['capture_lighting'] = None
        if variant['lighting_request_file'] is not None:
            rel = variant['lighting_request_file']; p = safe(root, rel)
            variant['capture_lighting'] = modules['capture_lighting'].validate_request(strict(p.read_bytes()), variant)
            variant['input_sha256'][rel] = sha(p)
        result = c.verify_annotations(root, m, variant)
        rp = f'data/{m["output_name"]}/report.json'; saved = strict(safe(root, rp).read_bytes())
        for key, value in result.items():
            require(saved.get(key) == value, 'Saved capture verification differs: '+key)
        require(saved.get('annotations_sha256') == sha(safe(root, f'data/{m["output_name"]}/annotations.json')),
                'Saved capture report has wrong annotation hash')
        preview = m['preview']; raw = c.preview_html(m)
        require(safe(root, preview['path']).read_bytes() == raw and sha_bytes(raw) == preview['sha256'],
                'Existing preview mismatch')
        hashes.update(variant['input_sha256'])
        hashes[rp] = sha(safe(root, rp))
        hashes[preview['path']] = preview['sha256']
    hashes.update(strict((HERE/'dependencies.json').read_bytes()))
    recheck(root, hashes)
    return modules, bundle, manifests, hashes

