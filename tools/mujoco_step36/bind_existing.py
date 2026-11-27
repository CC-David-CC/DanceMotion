"""Read-only binding to the accepted Step 34/35 adapters and receipts."""
from pathlib import Path
import hashlib
import importlib
import sys

EXPECTED = {
    'tools/mujoco_step34/pose_bridge.py': '607f2bc9783780ba5dad00ec6b11bac5c75c181030c13cb52b94da2e18c90ed4',
    'tools/mujoco_step35/bootstrap.py': '8302e59fece36418f56e1b3dae6497b244fef2cd7cf5d186c447f2edbb2b989e',
    'tools/mujoco_step35/physical_profile.py': 'c89c8c3e9f79ed68d3e91802474c545f0435033339fa9f21b4757407f12fa8b4',
    'tools/mujoco_step35/qualify.py': 'ba38cb20f1a5153f897e48d71af6ed0fdf94fd46fa762977cbdf0e31ce8c2cce',
}


def ordinary(root, relative):
    p = Path(relative)
    if p.is_absolute() or not p.parts or any(x in ('.', '..') for x in p.parts):
        raise ValueError('Expected a project-relative path: '+str(p))
    q = root
    for part in p.parts:
        q = q/part
        if q.is_symlink():
            raise ValueError('Symlink input/output is not permitted: '+str(q))
    q.resolve().relative_to(root.resolve())
    return q


def bind(root):
    root = Path(root).resolve()
    snapshots = {}
    for rel, sha in EXPECTED.items():
        p = ordinary(root, rel)
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError('Accepted adapter changed: '+rel+'; stop for inspection')
        snapshots[str(p)] = raw
    step35 = root/'tools/mujoco_step35'
    for name in ('bootstrap', 'physical_profile', 'qualify'):
        previous = sys.modules.get(name)
        if previous is not None and Path(previous.__file__).resolve() != step35/(name+'.py'):
            raise ValueError('Conflicting imported module: '+name)
    sys.path.insert(0, str(step35))
    bootstrap = importlib.import_module('bootstrap')
    bridge, prior = bootstrap.load_bridge(root)
    snapshots.update(prior)
    rig, shoe, validate_scene, prior = bridge.bind_project(root)
    snapshots.update(prior)
    pp = importlib.import_module('physical_profile')
    ground = importlib.import_module('qualify')
    return bridge, rig, pp, ground, validate_scene, snapshots


def accepted_inputs(root, bridge, rig, pp, ground, validate_scene, snapshots):
    clip, prior, _ = bridge.validate_evidence(root, 'data/phrase_step33.json',
        'data/phrase_step33_inspection_rechecked_report.json', validate_scene)
    snapshots.update(prior)
    _, prior_sha = ground.validate_receipts(root, bridge, clip, snapshots)
    base = ordinary(root, 'data/mujoco_step35')
    raw = (base/'report.json').read_bytes()
    report = bridge.strict_json(raw)
    require = bridge.require
    require(report.get('status') == 'MUJOCO_GROUND_PROBE_VERIFIED', 'Step 35 not accepted')
    require(report.get('mujoco_version') == bridge.MUJOCO_VERSION, 'Step 35 engine differs')
    require(report.get('accepted_pose_bridge_report_sha256') == prior_sha,
            'Step 35 receipt does not match Step 34')
    require(report.get('source_sha256') == bridge.digest(snapshots[str(root/'data/phrase_step33.json')]),
            'Step 35 source differs')
    snapshots[str(base/'report.json')] = raw
    profile, geoms = pp.joint_profile(rig), pp.proxy_geometries(rig)
    expected_xml = pp.make_xml(rig, profile, geoms).encode()
    xml_path = ordinary(root, 'data/mujoco_step35/physics_model.xml')
    xml_raw = xml_path.read_bytes()
    require(xml_raw == expected_xml and bridge.digest(xml_raw) == report.get('model_sha256'),
            'Accepted mechanical model or generator differs')
    snapshots[str(xml_path)] = xml_raw
    profile_path = ordinary(root, 'data/mujoco_step35/physical_profile.json')
    raw_profile = profile_path.read_bytes()
    require(bridge.strict_json(raw_profile) == pp.profile_record(rig, profile, geoms),
            'Step 35 physical-profile sidecar differs')
    snapshots[str(profile_path)] = raw_profile
    # Preserve and qualify the recorded input chain rather than silently regenerating it.
    for entry in report.get('unpowered_drops', []):
        name = entry.get('trace_file')
        require(name in ('drop_1000hz.jsonl', 'drop_2000hz.jsonl'), 'Unexpected Step 35 trace')
        path = ordinary(root, 'data/mujoco_step35/'+name)
        data = path.read_bytes()
        require(bridge.digest(data) == entry.get('trace_sha256'), 'Step 35 trace changed: '+name)
        snapshots[str(path)] = data
    require(len(report.get('unpowered_drops', [])) == 2, 'Missing Step 35 drop pair')
    mass_path = ordinary(root, 'data/mujoco_step35/mass_properties.json')
    mass_raw = mass_path.read_bytes()
    snapshots[str(mass_path)] = mass_raw
    return clip, report, xml_raw.decode(), profile, geoms, bridge.strict_json(mass_raw)
