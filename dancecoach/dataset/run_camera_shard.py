"""Render, label and verify one explicit camera shard; publish after all checks pass."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

tools = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('scene', type=Path)
parser.add_argument('bank', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--ids', nargs='+', required=True)
parser.add_argument('--frames', type=int, nargs='+', required=True)
args = parser.parse_args()
if len(set(args.ids)) != len(args.ids) or sorted(set(args.frames)) != args.frames:
    parser.error("Provide unique camera IDs and increasing unique frames")
if args.output.exists():
    parser.error("Output already exists; choose a new shard directory")
args.output.parent.mkdir(parents=True,exist_ok=True)
base = ['blender','-b','-t','2',str(args.scene),'--python-exit-code','1','-P']
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
    dest = Path(tmp)/'capture'
    start = time.monotonic()
    subprocess.run([*base,str(tools/'capture_camera_bank.py'),'--',str(args.bank),str(dest),
                    *args.ids,'--frames',*map(str,args.frames)],check=True,stdout=subprocess.DEVNULL)
    rendered = time.monotonic()
    captures = [dest/name/'capture.json' for name in args.ids]
    subprocess.run([*base,str(tools/'label_camera_capture.py'),'--',*map(str,captures)],
                   check=True,stdout=subprocess.DEVNULL)
    labeled = time.monotonic()
    png_bytes = joints = images = 0
    for camera,path in zip(args.ids,captures):
        record = json.loads(path.read_text())
        labels = json.loads(path.with_name('landmarks.json').read_text())
        assert labels['camera_id'] == record['camera_id'] == camera
        assert labels['capture_sha256'] == sha(path)
        assert [s['frame'] for s in record['samples']] == args.frames
        for shot,truth in zip(record['samples'],labels['samples'],strict=True):
            image = path.parent/shot['filename']
            assert sha(image) == shot['sha256'] == truth['image_sha256']
            assert shot['frame'] == truth['frame'] and shot['video_s'] == truth['video_s']
            assert len(truth['landmarks']) == len(labels['joint_ids'])
            joints += len(truth['landmarks'])
            images += 1
            png_bytes += image.stat().st_size
    report = dict(camera_ids=args.ids,frames=args.frames,scene_sha256=sha(args.scene),
                  bank_sha256=sha(args.bank),images=images,joint_records=joints,png_bytes=png_bytes,
                  render_wall_s=rendered-start,label_wall_s=labeled-rendered,blender_threads=2)
    (dest/'shard.json').write_text(json.dumps(report,indent=2)+'\n')
    dest.rename(args.output)
    print(json.dumps(report))
