"""Read-only adapter for the accepted two-person sequence; the reader is Step55's.

No kinematics, rays, renderer, or model. Absent surface measurements are explicit
null references, not empty measurements or copied ten-person evidence.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from dm55_io import (require, strict, safe, recheck, file_hash, object_id, token, Store, check_png_header)
from dm55_catalog import Catalog, PROFILE
from dm55_adapter import world_identity
from dm56_shared import HERE, WORK

ANNOTATIONS = 'data/capture_step52_sequence/annotations.json'
CAPTURE_REPORT = 'data/capture_step52_sequence/report.json'
PIPELINE_REPORT = 'data/step52/sequence_report.json'
PRIOR_WORK = 'data/observations_step55'

@dataclass
class Accepted:
    root: Path
    hashes: dict
    assets: dict
    by_path: dict
    store: Store
    annotations: dict
    source: dict
    source_rel: str
    world_id: str
    prior: Catalog
    report: dict
    def ref(self, path: str, pointer: str = '') -> dict:
        require(path in self.by_path, 'Unbound source artifact: ' + path)
        return {'asset_id': self.by_path[path], 'pointer': pointer}


def package_check() -> dict:
    manifest = strict((HERE / 'SHA256SUMS.json').read_bytes())
    require(isinstance(manifest, dict) and bool(manifest), 'Invalid package manifest')
    recheck(HERE, manifest)
    return manifest


def load_accepted(root: Path) -> Accepted:
    cp = strict((HERE / 'checkpoint.json').read_bytes())
    require(cp['schema'] == 'dancemotion.step56.accepted_inputs.v1', 'Unsupported checkpoint')
    recheck(root, cp['files'])
    assets = {}; by_path = {}
    for rel, sha in sorted(cp['files'].items()):
        aid = object_id('asset', [rel, sha]); by_path[rel] = aid
        assets[aid] = {'path': rel, 'sha256': sha,
                      'kind': 'rgb_image' if rel.endswith('.png') else 'supervision_source'}
    store = Store(root, assets)
    def doc(rel):
        return store.resolve({'asset_id': by_path[rel], 'pointer': ''})
    m = doc(ANNOTATIONS); report = doc(CAPTURE_REPORT); pipeline = doc(PIPELINE_REPORT)
    require(report['status'] == 'FIXED_CAMERA_SEQUENCE_VERIFIED', 'Incomplete sequence capture')
    require(pipeline['status'] == 'RECORDED_INSTANCES_SEQUENCE_VERIFIED', 'Incomplete recorded-instance pipeline')
    require(report['annotations_sha256'] == cp['files'][ANNOTATIONS], 'Capture annotation hash mismatch')
    require(report['inputs_unchanged'] is True and report['visibility_evaluated'] is False,
            'Unsupported capture qualification')
    require(report['complete_schedule_rendered'] is True and report['full_sequence_rendered'] is False,
            'Scope must remain the accepted excerpt')
    source_rel = m['source_manifest']; source = doc(source_rel)
    require(pipeline['source'] == source_rel, 'Wrong source scene')
    prior_report = doc(PRIOR_WORK + '/report.json')
    require(prior_report['status'] == 'OBSERVATION_INDEX_VERIFIED', 'Step55 checkpoint is incomplete')
    for rel, sha in prior_report['output_sha256'].items():
        require(cp['files'].get(rel) == sha, 'Prior index binding changed')
    prior = Catalog(doc(PRIOR_WORK+'/observations.json'), doc(PRIOR_WORK+'/supervision.json'),
                    doc(PRIOR_WORK+'/artifacts.json')['items'])
    a = Accepted(root, cp['files'], assets, by_path, store, m, source, source_rel,
                 world_identity(source), prior, report)
    check_source(a)
    return a


def check_source(a: Accepted) -> None:
    m = a.annotations; report = a.report; frames = m['frames']; cams = m['camera_order']
    require(m['schema'] == 'dancemotion.fixed_camera_geometric_capture.v2', 'Wrong sequence schema')
    # Deliberately fixture-bound source adapter. Generic reader/temporal core has no four-slot constraint.
    require(len(frames) == 25 and len(m['images']) == 100 and len(cams) == 4, 'Incomplete accepted excerpt')
    require(len(set(cams)) == 4 and set(cams) == set(m['cameras']), 'Camera inventory mismatch')
    require('inspection_camera' not in cams, 'Inspector is not a recording camera')
    require(len(a.source['frames']) == 1401 and a.source['fps'] == 100, 'Original recording changed')
    require(m['selected_source_frames'] == list(range(701, 798, 4)), 'Source frame selection changed')
    require(m['capture_schedule'] == report['capture_schedule'], 'Capture schedule changed')
    require(m['capture_schedule']['presentation_fps'] == 25, 'Presentation clock changed')
    require(report['people'] == 2 and report['image_joint_projection_checks'] == 6400,
            'Wrong person/label scope')
    require(len(m['joint_names']) == 32, 'Joint inventory changed')
    require(a.world_id not in a.prior.supervision['episodes'], 'Two-person sequence aliased to ten-person scene')
    require(m['simulation_steps_performed'] == 0 and m['animation_rebuilt'] is False,
            'Capture is no longer the existing recording')
    times = []; fs = {}
    for i, (f, scheduled) in enumerate(zip(frames, m['capture_schedule']['samples'])):
        si = f['source_sample_index']; sf = a.source['frames'][si]
        require(f['source_frame'] == 701 + 4*i and si == f['source_frame']-1, 'Source sample index changed')
        require(sf['frame'] == f['source_frame'] and sf['time_seconds'] == f['time_seconds'], 'Source time changed')
        require(scheduled['capture_index'] == i and scheduled['source_time_seconds'] == f['time_seconds']
                and scheduled['source_frame'] == f['source_frame'], 'Schedule is not source-aligned')
        require([p['id'] for p in f['people']] == ['dancer_001','dancer_002'], 'Scene identities changed')
        require([p['canonical_state'] for p in f['people']] == sf['people'], 'Wrong world state in labels')
        for p in f['people']:
            require(p['recording_sample']['source_time_seconds'] == f['time_seconds']
                    and p['recording_sample']['source_sample_index'] == si, 'Recording provenance clock changed')
            require(set(p['joints_world_m']) == set(m['joint_names']), 'Missing 3D labels')
        times.append(f['time_seconds']); fs[f['source_frame']] = f
    require(all(x < y for x,y in zip(times,times[1:])), 'Non-increasing source clock')
    require(times == report['recorded_times_seconds'], 'Capture report clock mismatch')
    seen = set()
    for im in m['images']:
        key = (im['source_frame'], im['camera_id'])
        require(key not in seen and key[0] in fs and key[1] in cams, 'Duplicate or foreign image')
        seen.add(key)
        f = fs[key[0]]
        require(im['time_seconds'] == f['time_seconds'], 'Image clock differs from world sample')
        require([p['id'] for p in im['people']] == ['dancer_001','dancer_002'], 'Projected identity mismatch')
        require(all(set(p['joints']) == set(m['joint_names']) for p in im['people']), 'Missing projected labels')
        require(a.hashes.get(im['path']) == im['file']['sha256'], 'Image hash detached from capture')
        raw = a.store.read(a.by_path[im['path']])
        require(len(raw) == im['file']['bytes'], 'Image byte count changed')
        check_png_header(raw, im['file']['width'], im['file']['height'])
    require(seen == {(f, c) for f in fs for c in cams}, 'Incomplete camera-time grid')


def build_catalog(a: Accepted) -> Catalog:
    m = a.annotations; eid = a.world_id
    lineages = sorted({x for r in m['recording_instances']['recordings'].values()
                       for x in ('recording:'+r['canonical_sha256'], 'experiment:'+r['source_report_sha256'])})
    episode = {'source_scene': a.ref(a.source_rel),
               'recording_provenance': a.ref(ANNOTATIONS, '/recording_instances'),
               'lineage_tokens': lineages, 'leakage_group_id': object_id('lineage', lineages),
               'split_assignment': 'unassigned'}
    truth = {'schema': 'dancemotion.observation_supervision.v1', 'episodes': {eid: episode},
             'world_samples': {}, 'views': {}, 'sessions': {}, 'bindings': {},
             'source_acceptance': {'capture_report': a.ref(CAPTURE_REPORT),
                                   'instance_pipeline_report': a.ref(PIPELINE_REPORT)},
             'meaning': 'Exact source references; no new geometry or inferred association. Surface queries not measured.'}
    sid = object_id('session', [eid, 'single_small'])
    truth['sessions'][sid] = {'episode_id': eid, 'appearance_label': 'single_small',
                             'source_annotations': a.ref(ANNOTATIONS)}
    worlds = {}
    for i,f in enumerate(m['frames']):
        wid = object_id('world', [eid, f['source_sample_index']]); worlds[f['source_frame']] = wid
        truth['world_samples'][wid] = {'episode_id': eid, 'source_frame': f['source_frame'],
            'timestamp_s': f['time_seconds'],
            'source_state_ref': a.ref(a.source_rel, f'/frames/{f["source_sample_index"]}'),
            'joint_truth_ref': a.ref(ANNOTATIONS, f'/frames/{i}/people')}
    rows = []
    for i,im in enumerate(m['images']):
        cam = im['camera_id']; wid = worlds[im['source_frame']]
        vid = object_id('view', [wid, cam]); stream = object_id('stream', [sid, cam])
        oid = object_id('obs', [stream, im['time_seconds'], im['file']['sha256']])
        truth['views'][vid] = {'world_sample_id': wid, 'source_camera_id': cam,
            'camera_sample_ref': a.ref(ANNOTATIONS, '/cameras/'+token(cam)),
            'projected_labels_ref': a.ref(ANNOTATIONS, f'/images/{i}/people'),
            'surface_queries_ref': None, 'surface_query_indices': [],
            'surface_measurement_status': 'not_measured'}
        truth['bindings'][oid] = {'appearance_session_id': sid, 'view_id': vid}
        rows.append({'id':oid, 'stream_id':stream, 'timestamp_s':im['time_seconds'],
                     'width':im['file']['width'], 'height':im['file']['height'],
                     'image_asset_id':a.by_path[im['path']]})
    return Catalog({'schema':'dancemotion.sensor_observations.v1', 'input_profile':PROFILE,
                    'items':sorted(rows,key=lambda x:x['id'])}, truth, a.assets)


def load_output(root: Path) -> Catalog:
    def doc(name): return strict(safe(root, WORK+'/'+name+'.json').read_bytes())
    registry = doc('artifacts')
    require(registry['schema'] == 'dancemotion.artifact_registry.v1' and set(registry) == {'schema','items'},
            'Malformed artifact registry')
    return Catalog(doc('observations'), doc('supervision'), registry['items'])
