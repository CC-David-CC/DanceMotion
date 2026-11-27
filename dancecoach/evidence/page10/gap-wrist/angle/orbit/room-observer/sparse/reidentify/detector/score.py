from pathlib import Path
import hashlib,json
import numpy as np

here=Path(__file__).resolve().parent
path=here/'frozen.json'
rows=json.loads(path.read_text())['rows']
cohorts=json.loads((here.parent/'cotracker-scores.json').read_text())
scores={}
for take in cohorts:
    rig=json.loads((here.parents[3]/take/'cameras.json').read_text())
    motion=here.parents[8]/rig['trial']/'motion.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig['motion_sha256']
    truth=np.load(motion)['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
    for app in ('room','green'):
        for method in ('native','flip','association'):
            selected=[r for r in rows if (r['take'],r['appearance'],r['method'])==(take,app,method) and r['tick']>0]
            def stats(records):
                errors={r['tick']:float(100*np.linalg.norm(np.array(r['world_m'])-truth[r['tick']])) for r in records if r['world_m'] is not None}
                return dict(tested=len(records),reported=len(errors),within10=sum(e<=10 for e in errors.values()),errors_cm=errors)
            loss=stats([r for r in selected if r['tick'] in cohorts[take]['interruptions']])
            scores[f'{take}/{app}/{method}']=dict(interruptions=loss,all_samples=stats(selected),
                passed=loss['reported']>=loss['tested']/2 and loss['within10']>=.9*loss['reported'])
            print(take,app,method,loss)
(here/'scores.json').write_text(json.dumps(dict(frozen_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scores=scores),indent=2)+'\n')
