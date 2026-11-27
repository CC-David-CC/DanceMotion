"""Read-only adapter from the accepted Step 54 checkpoint to observation records.

The source adapter is intentionally fixture-bound. The catalog/selectors are not
four-slot structures. No new geometry, rendered pixels, or motion is generated.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import struct
from dm55_io import *
from dm55_catalog import Catalog, PROFILE

HERE = Path(__file__).resolve().parent
REPORT = 'data/occlusion_step54/report.json'
SURFACES = 'data/occlusion_step54/observations.json'
LIGHTING = 'data/lighting_step53/report.json'
WORK = 'data/observations_step55'
VIEW = 'renders/observations_step55'
RETURN = 'data/observations_step55_return.zip'


@dataclass
class Accepted:
    root: Path
    hashes: dict
    assets: dict
    by_path: dict
    store: Store
    report: dict
    surfaces: dict
    annotations: dict
    annotation_paths: dict
    source: dict
    source_rel: str
    world_id: str  # Once per hash-verified, read-only source snapshot.

    def ref(self, path: str, pointer_path: str = '') -> dict:
        require(path in self.by_path, 'Unbound source artifact: ' + path)
        return {'asset_id': self.by_path[path], 'pointer': pointer_path}


def package_check() -> dict:
    expected = strict((HERE/'SHA256SUMS.json').read_bytes())
    require(isinstance(expected, dict) and bool(expected), 'Empty package manifest')
    recheck(HERE, expected)
    return expected


def load_accepted(root: Path) -> Accepted:
    root = root.resolve()
    checkpoint = strict((HERE/'checkpoint.json').read_bytes())
    require(checkpoint['schema'] == 'dancemotion.step55.accepted_inputs.v1', 'Unsupported checkpoint')
    hashes = checkpoint['files']
    recheck(root, hashes)
    assets = {}
    by_path = {}
    for rel, sha in sorted(hashes.items()):
        aid = object_id('asset', [rel, sha])
        assets[aid] = {'path': rel, 'sha256': sha,
                       'kind': 'rgb_image' if rel.endswith('.png') else 'supervision_source'}
        by_path[rel] = aid
    store = Store(root, assets)
    def doc(rel): return store.resolve({'asset_id':by_path[rel], 'pointer':''})
    report, s, light = doc(REPORT), doc(SURFACES), doc(LIGHTING)
    require(report['status'] == 'GEOMETRIC_FIRST_SURFACE_VERIFIED', 'Incomplete Step 54')
    require(report['observations_sha256'] == hashes[SURFACES], 'Occlusion report binding changed')
    require(report['inputs_unchanged'] is True and report['visibility_evaluated'] is False,
            'Unsupported first-surface semantics')
    require(s['schema'] == 'dancemotion.first_surface_observations.v1', 'Unsupported obstruction format')
    require(light['status'] == 'LIGHTING_IMAGE_LABEL_COMPARISON_VERIFIED', 'Incomplete Step 53')
    require(light['inputs_unchanged'] is True, 'Lighting changed its inputs')
    paths = {}; annotations = {}
    for condition, info in sorted(s['capture_annotations'].items()):
        rel = info['path']
        require(rel in hashes and hashes[rel] == info['sha256'], 'Unbound capture annotations')
        require(light['capture_annotations'][condition] == info, 'Lighting/occlusion annotation mismatch')
        paths[condition] = rel; annotations[condition] = doc(rel)
    require(set(annotations) == set(light['conditions']), 'Missing appearance condition')
    base = annotations['single_small']
    source_rel = base['source_manifest']
    # The current capture format stores source_manifest as a project-relative path.
    require(isinstance(source_rel, str) and source_rel in hashes, 'Unbound canonical scene')
    source = doc(source_rel)
    accepted = Accepted(root, hashes, assets, by_path, store, report, s, annotations, paths, source, source_rel, world_identity(source))
    check_source_correspondence(accepted)
    return accepted


def check_source_correspondence(a: Accepted) -> None:
    """Validate exact joins, not a new ray or kinematic algorithm."""
    s = a.surfaces; base = a.annotations['single_small']
    cameras = list(base['camera_order'])
    require(len(set(cameras)) == len(cameras) and set(cameras) == set(base['cameras']), 'Camera inventory mismatch')
    require('inspection_camera' not in cameras, 'Inspector is not an observation stream')
    frames = base['frames']; frame_map = {f['source_frame']: f for f in frames}
    require(len(frames) == len(frame_map) and list(frame_map) == base['selected_source_frames'] == s['source_frames'],
            'Missing/duplicate source sample')
    require(all(frames[i]['time_seconds'] < frames[i+1]['time_seconds'] for i in range(len(frames)-1)),
            'Source time is not strictly increasing')
    for f in frames:
        si = f['source_sample_index']
        require(type(si) is int and 0 <= si < len(a.source['frames']), 'Bad original sample index')
        sf = a.source['frames'][si]
        require(sf['frame'] == f['source_frame'] and sf['time_seconds'] == f['time_seconds'], 'Original source clock changed')
        require([p['canonical_state'] for p in f['people']] == sf['people'], 'Labels differ from authoritative recorded state')
        require([p['id'] for p in f['people']] == s['person_ids'], 'Person registry changed')
        for p in f['people']:
            require(set(p['joints_world_m']) == set(base['joint_names']), 'Missing 3D joint labels')
            require(p['recording_sample']['source_time_seconds'] == f['time_seconds'] and
                    p['recording_sample']['source_sample_index'] == si, 'Recording timestamp/index changed')
    fields = ('source_manifest','inspection_report','blend_file','source_sample_count','source_fps',
              'selected_source_frames','camera_order','joint_names','skeleton_edges','cameras','frames',
              'recording_instances','render_settings','capture_schedule')
    base_images = {}
    for i, im in enumerate(base['images']):
        k = (im['source_frame'], im['camera_id'])
        require(k not in base_images, 'Duplicate camera/time image')
        base_images[k] = (i, im)
    require(set(base_images) == {(f, c) for f in frame_map for c in cameras}, 'Incomplete camera/time grid')
    for condition, m in a.annotations.items():
        for key in fields: require(m.get(key) == base.get(key), 'Changed geometric field: '+condition+'/'+key)
        require(len(m['images']) == len(base['images']), 'Missing appearance image')
        keys = set()
        for im in m['images']:
            key = (im['source_frame'], im['camera_id'])
            require(key not in keys and key in base_images, 'Duplicate/unmatched appearance image')
            keys.add(key)
            original = base_images[key][1]
            for k in ('source_frame','time_seconds','camera_id','people'):
                require(im[k] == original[k], 'Appearance changed image labels: '+k)
            rel = im['path']
            require(a.hashes.get(rel) == im['file']['sha256'], 'Image hash differs from accepted capture')
            raw = a.store.read(a.by_path[rel])
            require(len(raw) == im['file']['bytes'], 'Bound PNG size changed')
            check_png_header(raw,im['file']['width'],im['file']['height'])
    expected = {}
    for f in frames:
        for cam in cameras:
            image = base_images[(f['source_frame'], cam)][1]
            ip = {p['id']: p for p in image['people']}
            for p in f['people']:
                require(set(ip[p['id']]['joints']) == set(base['joint_names']), 'Missing projected joint')
                for joint in base['joint_names']:
                    expected[(f['source_frame'], cam, p['id'], joint)] = (f, p, ip[p['id']]['joints'][joint])
    seen = set(); counts = Counter()
    for q in s['queries']:
        key = (q['source_frame'], q['camera_id'], q['person_id'], q['joint'])
        require(key not in seen and key in expected, 'Duplicate/foreign obstruction query')
        seen.add(key); f,p,proj = expected[key]
        require(q['time_seconds'] == f['time_seconds'] and q['source_sample_index'] == f['source_sample_index'], 'Occlusion time mismatch')
        require(q['joint_world_m'] == p['joints_world_m'][q['joint']] and q['original_projection'] == proj,
                'Occlusion detached from geometric labels')
        require(q['recording_sample'] == p['recording_sample'], 'Occlusion source identity mismatch')
        counts[q['surface']['classification']] += 1
    require(seen == set(expected), 'Incomplete obstruction query grid')
    require(len(seen) == a.report['queries'], 'Occlusion query count mismatch')
    require(dict(counts) == {k:v for k,v in a.report['classification_counts'].items() if v}, 'Classification count mismatch')


def world_identity(source: dict) -> str:
    """Fingerprint the authoritative world, excluding its observing camera rig.

    The source artifact still has its full byte hash. This content identity binds
    room geometry, motion provenance, the sample clock, and every recorded state.
    Lighting, camera definitions and the inspection viewpoint are not world state.
    """
    import hashlib
    import json
    h = hashlib.sha256()
    header = {'profile':'canonical_world_without_capture_metadata.v1',
              'fps':source['fps'], 'room':source['stage']['room'], 'motion':source['motion']}
    for value in (header, *source['frames']):
        raw=json.dumps(value,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()
        h.update(len(raw).to_bytes(8,'big')); h.update(raw)
    return 'episode_'+h.hexdigest()


def build_catalog(a: Accepted) -> Catalog:
    base = a.annotations['single_small']; base_rel = a.annotation_paths['single_small']
    episode_id = a.world_id
    provenance = base['recording_instances']
    lineage_tokens = sorted({
        token for r in provenance['recordings'].values()
        for token in ('recording:'+r['canonical_sha256'], 'experiment:'+r['source_report_sha256'])
    })
    episode = {'source_scene': a.ref(a.source_rel),
               'recording_provenance': a.ref(base_rel, '/recording_instances'),
               'lineage_tokens': lineage_tokens,
               'leakage_group_id': object_id('lineage', lineage_tokens),
               'split_assignment': 'unassigned'}
    truth = {'schema':'dancemotion.observation_supervision.v1',
             'episodes':{episode_id:episode},'world_samples':{},'views':{},'sessions':{},'bindings':{},
             'source_acceptance':{'first_surface_report':a.ref(REPORT),'lighting_report':a.ref(LIGHTING)},
             'meaning':'Privileged source references only. No learned inference or new truth computation.'}
    world_ids = {}
    for i,f in enumerate(base['frames']):
        wid = object_id('world', [episode_id,f['source_sample_index']])
        world_ids[f['source_frame']] = wid
        truth['world_samples'][wid] = {'episode_id':episode_id,'source_frame':f['source_frame'],
            'timestamp_s':f['time_seconds'],'source_state_ref':a.ref(a.source_rel, f'/frames/{f["source_sample_index"]}'),
            'joint_truth_ref':a.ref(base_rel,f'/frames/{i}/people')}
    queries = {}
    for qi,q in enumerate(a.surfaces['queries']):
        queries.setdefault((q['source_frame'],q['camera_id']),[]).append(qi)
    view_ids = {}
    for ii,im in enumerate(base['images']):
        key = (im['source_frame'],im['camera_id']); wid=world_ids[key[0]]
        vid=object_id('view',[wid,key[1]]); view_ids[key]=vid
        truth['views'][vid]={'world_sample_id':wid,'source_camera_id':key[1],
            'camera_sample_ref':a.ref(base_rel,'/cameras/'+token(key[1])),
            'projected_labels_ref':a.ref(base_rel,f'/images/{ii}/people'),
            'surface_queries_ref':a.ref(SURFACES,'/queries'), 'surface_query_indices':queries[key]}
    rows=[]
    for condition,m in sorted(a.annotations.items()):
        session_id=object_id('session',[episode_id,condition])
        truth['sessions'][session_id]={'episode_id':episode_id,'appearance_label':condition,
                                     'source_annotations':a.ref(a.annotation_paths[condition])}
        for im in m['images']:
            sid=object_id('stream',[session_id,im['camera_id']])
            # Not based on camera list order or a positional slot.
            oid=object_id('obs',[sid,im['time_seconds'],im['file']['sha256']])
            rows.append({'id':oid,'stream_id':sid,'timestamp_s':im['time_seconds'],
                         'width':im['file']['width'],'height':im['file']['height'],'image_asset_id':a.by_path[im['path']]})
            truth['bindings'][oid]={'appearance_session_id':session_id,
                                   'view_id':view_ids[(im['source_frame'],im['camera_id'])]}
    return Catalog({'schema':'dancemotion.sensor_observations.v1','input_profile':PROFILE,
                    'items':sorted(rows,key=lambda x:x['id'])},truth,a.assets)


def examples(c: Catalog) -> dict:
    groups=c.all_groups()
    histories=[{'stream_id':s,'observation_ids':c.history(s)} for s in c.stream_ids]
    # Selection-only demonstration: four, two, one views at the retained times.
    session=sorted(c.supervision['sessions'])[0]
    worlds=sorted(c.supervision['world_samples'], key=lambda w:c.supervision['world_samples'][w]['timestamp_s'])
    demo=[]
    for i,w in enumerate(worlds):
        ids=[oid for oid,b in c.supervision['bindings'].items() if b['appearance_session_id']==session
             and c.supervision['views'][b['view_id']]['world_sample_id']==w]
        ids.sort(key=lambda x:c.by_id[x]['stream_id'])
        take=max(1,len(ids)//(2**i))
        demo.append({'world_sample_id':w,'group_id':c.group(ids[:take])['id'],
                     'observation_ids':sorted(ids[:take])})
    return {'schema':'dancemotion.observation_selections.v1','groups':groups,'stream_histories':histories,
            'membership_demo':{'meaning':'Explicit view selection, not simulated dropout or learned fusion','steps':demo},
            'no_observation_semantics':'An empty input list carries no image; no padding, interpolation or prediction is generated.',
            'split_assignment':'unassigned; all appearance/camera/subset variants share source lineage'}
