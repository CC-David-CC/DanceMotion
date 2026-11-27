"""Evaluate frozen COCO right-arm estimates on the known single-dancer rehearsal."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive',type=Path)
parser.add_argument('run_report',type=Path)
group=parser.add_mutually_exclusive_group()
group.add_argument('--detector',action='store_true',help='Score the original detector boxes (cutoff 0.8).')
group.add_argument('--detector-070',action='store_true',help='Score the alternative detector boxes (cutoff 0.7).')
args=parser.parse_args()
def read(path):
    return json.loads(path.read_text())

folder=args.archive/('vitpose-detector' if args.detector else 'vitpose-full-frame')
if args.detector_070:
    folder=args.archive/'vitpose-detector-070'
pred=read(folder/'predictions.json')
assert pred['manifest_sha256']==hashlib.sha256((folder/'boxes.json').read_bytes()).hexdigest()
def keyed(rows):
    return {(r['case'],r['view'],r['tick']):r for r in rows}

manifest=keyed(read(folder/'boxes.json'))
baseline=keyed(read(args.archive/'vitpose-full-frame/boxes.json'))
assert {k:v['sha256'] for k,v in manifest.items()}=={k:v['sha256'] for k,v in baseline.items()}
assert set(keyed(pred['rows']))==set(manifest) and len(pred['rows'])==len(manifest)
source=read(args.archive/'sampled-rise.json')
calibration=Path(__file__).resolve().parents[2]/read(args.run_report)['calibration_file']
assert hashlib.sha256(calibration.read_bytes()).hexdigest()==source['calibration_sha256']
views=read(calibration)['views']
rows=[]
for row in pred['rows']:
    case,name,frame=row['case'],row['view'],row['tick']
    ref=next(r for r in source['intervals'][case][name]['rows'] if r['frame']==frame)
    truth=np.array(views[name]['pixels'])[::10][ref['source_candidates'],:,:2]
    box_count=len(manifest[case,name,frame]['boxes'])
    assert box_count==len(row['poses'])
    if box_count!=1:
        rows.append(dict(case=case,view=name,frame=frame,box_count=box_count,estimate=None,
                         source_min=ref['source_min'],source_max=ref['source_max'],baseline=ref['estimate']))
        continue
    pose,=row['poses']
    arm=np.array(pose['points'])[[6,8,10]]
    scores=np.array(pose['scores'])[[6,8,10]]
    lengths=np.linalg.norm(np.diff(arm,axis=0),axis=1)
    valid=scores.min()>=.2 and lengths.min()>=2
    rise=float((arm[0,1]-arm[2,1])/sum(lengths)) if valid else None
    error=np.linalg.norm(truth[:,21]-arm[-1],axis=1)
    opposite=np.linalg.norm(truth[:,20]-arm[-1],axis=1)
    rows.append(dict(case=case,view=name,frame=frame,box_count=box_count,score_min=float(scores.min()),
                     estimate=rise,source_min=ref['source_min'],source_max=ref['source_max'],
                     baseline=ref['estimate'],wrist_error_max_px=float(error.max()),
                     always_nearer_right=bool(np.all(error<opposite))))
summary={}
for case,view in sorted({(r['case'],r['view']) for r in rows}):
    group=[r for r in rows if (r['case'],r['view'])==(case,view)]
    usable=[r for r in group if r['estimate'] is not None]
    above=[r for r in group if r['source_min']>0]
    summary[case+' '+view]=dict(samples=len(group),accepted=len(usable),
        accepted_within_10px=sum(r['wrist_error_max_px']<=10 for r in usable),
        source_above=len(above),correct_above=sum((r['estimate'] or 0)>0 for r in above),
        wrong_above=sum((r['estimate'] or 0)>0 and r['source_max']<0 for r in group),
        estimated_peak=max((r['estimate'] for r in usable),default=None))
(folder/'evaluation.json').write_text(json.dumps(dict(min_joint_score=.2,summary=summary,rows=rows),indent=2)+'\n')
print(summary)
print(next(r for r in rows if (r['case'],r['view'],r['frame'])==('retry','front',62)))
