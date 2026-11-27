"""Step66 artifact contracts and exact dependency checks; no physical calculations."""
from __future__ import annotations

import copy
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PACKAGE = 'tools/mujoco_step66'
WORK = 'data/mujoco_step66'
RETURN = 'data/mujoco_step66_return.zip'
FAILURE_RETURN = 'data/mujoco_step66_failure_return.zip'
INSTALL_RECEIPT = 'data/step66_episode_installation.json'
PRIOR_REPORT = 'data/mujoco_step50/report.json'
MODEL = 'data/mujoco_step50/actuated_model.xml'
SCHEMA = 'dancemotion.step66.motion_qualification_pilot.v1'
PARENT_GROUP = 'step50_fixed_stance_whole_body_and_step66_arm_compositions'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def strict(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def bad(value):
        raise ValueError('Nonfinite JSON value: ' + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def safe(root, relative):
    root, rel = Path(root), Path(relative)
    require(not root.is_symlink(), 'Symlink project root refused')
    require(not rel.is_absolute() and rel.parts and '..' not in rel.parts,
            'Project-relative ordinary path required')
    path = root
    for part in rel.parts:
        path /= part
        require(not path.is_symlink(), 'Symlink refused: ' + str(path))
    path.resolve().relative_to(root.resolve())
    return path


def read(root, relative):
    return strict(safe(root, relative).read_bytes())


def publish(path, value):
    raw = value if isinstance(value, bytes) else encoded(value)
    with Path(path).open('xb') as stream:
        stream.write(raw)


def package_check():
    manifest = read(HERE, 'SHA256SUMS.json')
    paths = [p for p in HERE.rglob('*') if '__pycache__' not in p.parts]
    require(not any(p.is_symlink() for p in paths), 'Symlink in installed package')
    actual = {p.relative_to(HERE).as_posix() for p in paths if p.is_file()}
    require(actual == set(manifest) | {'SHA256SUMS.json'}, 'Package inventory differs')
    for relative, expected in manifest.items():
        require(digest(safe(HERE, relative).read_bytes()) == expected,
                'Package file changed: ' + relative)
    return dict(manifest, **{'SHA256SUMS.json': digest((HERE / 'SHA256SUMS.json').read_bytes())})


def checkpoint():
    return read(HERE, 'checkpoint.json')


def verify_files(root, expected):
    for relative, wanted in expected.items():
        path = safe(root, relative)
        require(path.is_file(), 'Required original file is missing: ' + relative)
        require(digest(path.read_bytes()) == wanted, 'Accepted dependency differs: ' + relative)


def source_hashes(installed):
    result = dict(checkpoint()['files'])
    for relative, entry in read(HERE, 'migration.json')['files'].items():
        wanted = entry['after'] if installed else entry['before']
        if wanted is None:
            result.pop(relative, None)
        else:
            result[relative] = wanted
    return result


def bind_module(root, folder, name):
    directory = safe(root, folder)
    old = sys.modules.get(name)
    require(old is None or Path(old.__file__).resolve() == directory / (name + '.py'),
            'Foreign project module: ' + name)
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    module = importlib.import_module(name)
    require(Path(module.__file__).resolve() == directory / (name + '.py'),
            'Wrong project module: ' + name)
    return module


def check_loaded_sources(root, expected):
    """Check project scientific Python; vendor environment is recorded separately."""
    root = Path(root).resolve()
    seen = {}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix != '.py' or not path.is_relative_to(root):
            continue
        relative = path.relative_to(root).as_posix()
        if '.venv' in path.parts or relative.startswith(PACKAGE + '/'):
            continue
        require(relative in expected, 'Undeclared imported project source: ' + relative)
        raw = safe(root, relative).read_bytes()
        require(digest(raw) == expected[relative], 'Imported source differs: ' + relative)
        seen[relative] = digest(raw)
    return seen


def baseline_records(root, prior):
    """The full old integration streams are mandatory, never review subsets."""
    result = {}
    for suffix, dt in (('1000hz', .001), ('2000hz', .0005)):
        label = 'whole_left_' + suffix
        matches = [t for t in prior['trials'] if t['label'] == label]
        require(len(matches) == 1, 'Missing or duplicate accepted whole-left witness')
        trial = matches[0]
        require(trial['completed'] is True and trial['motion_verdict']['passed'] is True,
                'Whole-left witness was not physically qualified')
        require(trial['timestep_s'] == dt and abs(trial['duration_s'] - 14.) < 1e-8,
                'Accepted witness clocks differ')
        require(trial['trace_file'] == label + '.jsonl.gz'
                and trial['canonical_file'] == label + '_canonical.jsonl.gz',
                'Unexpected original witness paths')
        raw = safe(root, 'data/mujoco_step50/' + trial['trace_file']).read_bytes()
        require(digest(raw) == trial['trace_sha256'], 'Dense accepted recording differs: ' + label)
        rows = [strict(line) for line in gzip.decompress(raw).splitlines()]
        require(len(rows) == trial['trace_samples'] == trial['integration_steps'] + 1
                and trial['integration_steps'] == round(14. / dt),
                'Dense accepted integration clock is incomplete')
        canonical = safe(root, 'data/mujoco_step50/' + trial['canonical_file']).read_bytes()
        require(digest(canonical) == trial['canonical_sha256'], 'Canonical witness differs: ' + label)
        result[label] = (trial, rows)
    return result


def experiment_plan(prior):
    import dm66_reference as references
    trial_plan = references.plan_trials()
    return {
        'schema': SCHEMA,
        'trial_plan': trial_plan,
        'references': references.references(prior),
        'command_plan_audit': references.verify_plan_preservation(prior, references.references(prior)),
        'controller': copy.deepcopy(prior['plan']['controller']),
        'numerical_solver': copy.deepcopy(prior['plan']['numerical_solver']),
        'original_joint_contact_limits': copy.deepcopy(prior['plan']['original_joint_contact_limits']),
        'lower_body_limits': copy.deepcopy(prior['plan']['lower_body_limits']),
        'com_reference_ground_alignment_z_m': prior['plan']['com_reference_ground_alignment_z_m'],
        'maximum_integration_steps': sum(round(p['duration_s'] / p['timestep_s']) for p in trial_plan),
        'parent_report_sha256': checkpoint()['files'][PRIOR_REPORT],
        'related_source_group': PARENT_GROUP,
        'split_assignment': 'unassigned',
        'native_initial_state': 'Same declared Step50 initial state; no subsequent state assignment or repair.',
        'candidate_difference': 'Only desired arm coordination; leg/torso tracks, amplitudes, axes and speed bounds preserved.',
        'rate_pair_meaning': 'Two integration-rate witnesses per reference, not a convergence-rate estimate.',
        'automatic_retuning': False,
        'automatic_promotion': False,
        'human_recordings_or_pretrained_human_pose_weights': False,
        'return_packet': 'Complete canonical states and 100Hz subsets of dense diagnostic/controller streams; dense scoring originals remain local.',
    }
