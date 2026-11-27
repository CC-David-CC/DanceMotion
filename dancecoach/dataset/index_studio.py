"""Index and verify synchronized shared-room fixtures with their motion ancestry."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
phrases = root.parent / 'motiongpt/standing-set/phrases'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def origins(phrase):
    sources = load(phrases/phrase/'composition.json')['sources']
    for source in sources:
        motion = phrases.parent / ('raise-' + source['side']) / 'motion.npz'
        if digest(motion) != source['source_sha256']:
            raise ValueError(f'Motion ancestry mismatch for {motion}')
    return [s['source_sha256'] for s in sources]


def index_scene(scene, subjects):
    folder = root/scene
    records = {}
    for capture_path in sorted(folder.glob('*/capture.json')):
        capture = load(capture_path)
        camera = capture['camera_id']
        labels = {}
        for path in capture_path.parent.glob('*landmarks.json'):
            annotations = load(path)
            if annotations['capture_sha256'] != digest(capture_path):
                raise ValueError(f'Stale labels in {path}')
            labels[annotations['subject']] = (path, {s['frame']:s for s in annotations['samples']})
        if labels.keys() != subjects.keys():
            raise ValueError(f'Missing subject in {capture_path}')
        for sample in capture['samples']:
            frame = sample['frame']
            image = capture_path.parent/sample['filename']
            image_hash = digest(image)
            if image_hash != sample['sha256']:
                raise ValueError(f'Image checksum mismatch in {image}')
            row = records.setdefault(frame,dict(scene=scene,frame=frame,video_s=sample['video_s'],
                simulation_s=sample['simulation_s'],split='development',subjects=subjects,views={}))
            if (sample['simulation_s'],sample['video_s']) != (row['simulation_s'],row['video_s']):
                raise ValueError(f'Unsynchronized frame {frame}')
            for path,frames in labels.values():
                if frames[frame]['image_sha256'] != image_hash or frames[frame]['video_s'] != row['video_s']:
                    raise ValueError(f'Mismatched frame in {path}')
            row['views'][camera] = dict(image=str(image.relative_to(root)),sha256=image_hash,
                calibration=str(capture_path.relative_to(root)),
                landmarks={s:str(path.relative_to(root)) for s,(path,_) in labels.items()})
    for row in records.values():
        if set(row['views']) != {'low-wide','close-static','mobile','wall-rear'}:
            raise ValueError('Incomplete synchronized group')
    return [records[f] for f in sorted(records)]


def main():
    solo = load(root/'shared-room/view-groups.json')
    pair = load(root/'two-dancer-room/composition.json')
    subjects = {}
    for entry in pair:
        phrase = Path(entry['source']).parents[2].name
        blend = phrases/phrase/'standing-controller-50hz/blender-views/front.blend'
        if digest(blend) != entry['sha256']:
            raise ValueError(f'Unverified source for {entry["subject"]}')
        subjects[entry['subject']] = dict(phrase=phrase,source_motion_hashes=origins(phrase),
                                          translation_m=entry['translation_m'])
    assert solo['source_blend_sha256'] == pair[0]['sha256']
    rows = index_scene('shared-room',{solo['subject']:subjects[solo['subject']]})
    rows += index_scene('two-dancer-room',subjects)
    standing = load(root/'studio-standing/performance.json')
    name = standing['performance']
    source = phrases.parent/'candidates'/name/'motion.npz'
    if digest(source) != standing['source_motion_sha256']:
        raise ValueError(f'Unverified source for {name}')
    rows += index_scene('studio-standing', {standing['subject']: dict(
        phrase=name, source_motion_hashes=[standing['source_motion_sha256']], translation_m=[0,0,0])})
    (root/'studio-samples.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))


if __name__ == '__main__':
    main()
