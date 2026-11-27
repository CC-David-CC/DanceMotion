from pathlib import Path
import hashlib,json
import numpy as np

here=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser()
group=parser.add_mutually_exclusive_group()
group.add_argument('--crop',action='store_true')
group.add_argument('--box',action='store_true')
group.add_argument('--mirror',action='store_true')
group.add_argument('--vitpose',action='store_true')
group.add_argument('--transfer',choices=['detected','full'])
args=parser.parse_args()
folder=here
for enabled,directory in [(args.crop,'crop'),(args.box,'box'),(args.mirror,'box/mirror'),(args.vitpose,'box/vitpose')]:
    if enabled:
        folder=here/directory
if args.transfer:
    folder=here/'box/vitpose/transfer'/args.transfer
path=folder/'frozen.json' 
rows=json.loads(path.read_text())
cohorts=json.loads((here.parents[1]/'cotracker-scores.json').read_text())
scores={}
for take,app,method in sorted({(r['take'],r['appearance'],r['method']) for r in rows}):
    rig=json.loads((here.parents[4]/take/'cameras.json').read_text())
    motion=here.parents[9]/rig['trial']/'motion.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig['motion_sha256']
    wrists=np.load(motion)['positions_y_up'][:,20:22][:,:,[0,2,1]]*[1,-1,1]
    subset=[r for r in rows if (r['take'],r['appearance'],r['method'])==(take,app,method)]
    def metrics(records):
        errors={r['tick']:np.linalg.norm(wrists[r['tick']]-r['world_m'],axis=1)*100 for r in records if r['world_m'] is not None}
        return dict(samples=len(records),reported=len(errors),accurate=sum(int(r<=10) for l,r in errors.values()),
                    closer_to_left=sum(int(l<r) for l,r in errors.values()),errors_cm={k:v.tolist() for k,v in errors.items()})
    result={'all':metrics(subset)}
    if take in cohorts:result['interruptions']=metrics([r for r in subset if r['tick'] in cohorts[take]['interruptions']])
    primary=result.get('interruptions',result['all'])
    result['passed']=primary['reported']>=.5*primary['samples'] and primary['accurate']>=.9*primary['reported']
    scores[f'{take}/{app}/{method}']=result
    print(take,app,method,' '.join(f'{k}={v}' for k,v in primary.items() if k!='errors_cm'))
(folder/'scores.json').write_text(json.dumps(dict(frozen_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scores=scores),indent=1)+'\n')
