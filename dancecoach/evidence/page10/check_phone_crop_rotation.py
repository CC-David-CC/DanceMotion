"""Compare full-frame and studio-color crop inference on identical phone JPEGs."""
import json
from pathlib import Path

import cv2
import numpy as np

from replay_pose_service import infer

here = Path(__file__).resolve().parent
archive = here / "phone-camera-rotation"
bank = here.parents[1] / "motiongpt/standing-set/clearance-bank/reserved-raises"
output = archive / "studio-crops"
output.mkdir(exist_ok=True)
native = json.loads((archive / "frozen.json").read_text())
def capture():
    metadata = {}
    tiles = []
    for key in sorted(native):
        image = cv2.imread(str(archive / (key + ".jpg")))
        blue, green, red = image.astype(int).transpose(2, 0, 1)
        y, x = np.where((red-green > 22) & (red-blue > 15))
        if len(x) <= 100:
            continue
        x0, x1 = np.percentile(x, [.5, 99.5])
        y0, y1 = np.percentile(y, [.5, 99.5])
        size = int(np.ceil(1.24 * max(x1-x0, y1-y0)))
        x0 = int(round((x0+x1-size)/2))
        y0 = int(round((y0+y1-size)/2))
        tile = cv2.getRectSubPix(image, (size,size), (x0+(size-1)/2, y0+(size-1)/2))
        tile = cv2.resize(tile, (320,320), interpolation=cv2.INTER_LINEAR)
        ok, jpeg = cv2.imencode('.jpg', tile, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        data = jpeg.tobytes()
        (output / (key+".jpg")).write_bytes(data)
        tiles.append(data)
        metadata[key] = dict(origin=[x0,y0], size=size)
    for (key, row), pose in zip(metadata.items(), infer(tiles), strict=True):
        assert pose["size"] == [320,320] and pose['producer']==native[key]['pose']['producer']
        row["pose"] = pose
    (output / "frozen.json").write_text(json.dumps(metadata)+"\n")


if not (output/'frozen.json').exists():
    capture()

def measure(row, side):
    pose = row["pose"]
    if pose['detected_up_to_two'] != 1:
        return None
    names = [side+"_"+part for part in ("shoulder","elbow","wrist")]
    if not all(k in pose["points"] for k in names):
        return None
    local = np.asarray([pose["points"][k] for k in names])
    if np.any((local < 0) | (local > 1)):
        return None
    arm = local*row["size"] + row["origin"]
    lengths = np.linalg.norm(np.diff(arm,axis=0),axis=1)
    if np.any((arm < 0) | (arm > [480,360])) or min(lengths)<2:
        return None
    return dict(height=float((arm[0,1]-arm[2,1])/lengths.sum()), wrist=arm[2].tolist())

metadata = json.loads((output/"frozen.json").read_text())
vitpose = {}
for folder in (bank,bank/'original-rig'):
    vitpose.update(json.loads((folder/'vitpose-predictions.json').read_text())['rows'])
rows = []
for ref in json.loads((bank/"view-change.json").read_text())["rows"]:
    row = {k:ref[k] for k in ("clip","side","source_tick","view")}
    side = row["side"]
    for layout,folder in [('original',bank/'original-rig'),('rotated',bank)]:
        key = ref[layout]["image_key"]
        tick = json.loads((folder/"images.json").read_text())[key]["tick"]
        target = .75*np.load(folder/row["clip"]/"capture"/(row["view"]+"-targets.npy"))[tick,0]
        own, other = (20,21) if side=="left" else (21,20)
        reference = ref[layout]["reference"]
        measured = {}
        for method, entry in [('native',dict(pose=native[key]['pose'],size=[480,360],origin=[0,0])),
                              ('crop',metadata.get(key))]:
            value = measure(entry,side) if entry else None
            if value:
                dist = np.linalg.norm(target[[own,other]]-value['wrist'],axis=1)
                value.update(nearer_correct_side=bool(dist[0]<dist[1]), wrist_error_px=float(dist[0]))
            measured[method] = value
        people = vitpose[key]
        candidate = None
        if len(people)==1 and ref[layout]['observed'] is not None:
            wrist = np.asarray(people[0][side+'_wrist'])*.75
            distances = np.linalg.norm(target[[own,other]]-wrist,axis=1)
            candidate = dict(height=ref[layout]['observed'], wrist=wrist.tolist(),
                             wrist_error_px=float(distances[0]), nearer_correct_side=bool(distances[0]<distances[1]))
        row[layout] = dict(reference=reference, vitpose_png=candidate, **measured)
    rows.append(row)
summary = {}
for method in ('native','crop','vitpose_png'):
    all_views = [r[k] for r in rows for k in ('original','rotated')]
    raised = [v for v in all_views if v['reference']>0]
    reported = [v for v in all_views if v[method]]
    pairs = [r for r in rows if all(r[k][method] for k in ('original','rotated'))]
    summary[method] = dict(reported=len(reported), paired=len(pairs), raised_possible=len(raised),
        raised_reported=sum(bool(v[method]) for v in raised),
        raised_identified=sum(bool(v[method] and v[method]['height']>0 and v[method]['nearer_correct_side']) for v in raised),
        nearer_opposite_or_tied=sum(not v[method]['nearer_correct_side'] for v in reported),
        false_raised=sum(v['reference']<=0 and v[method]['height']>0 for v in reported))
(output/"scores.json").write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+"\n")
print(summary)
