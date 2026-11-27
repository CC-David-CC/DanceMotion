"""Compare matched OmniControl batches with only the timing of the trunk transfer changed."""
import json
from pathlib import Path
import numpy as np
from level_shoe_screen import BASE, screen
from omni_alignment import HERE

rows=[]
for new_path in sorted((HERE/'omni-advance').glob('*/*/generation.json')):
    new=new_path.parent
    old=HERE/'omni-trunk'/new.parent.name/new.name
    a=json.loads((old/'generation.json').read_text())
    b=json.loads(new_path.read_text())
    assert b.pop('transfer_advance_s')==.6 and a==b
    side=new.parent.name.split('-')[0]
    sign=1 if side=='left' else -1
    with np.load(old/'motion.npz') as control,np.load(new/'motion.npz') as test:
        h=control['hint_joints']
        np.testing.assert_array_equal(test['hint_joints'],h)
        np.testing.assert_array_equal(test['hint_ticks'],control['hint_ticks'])
        trunk=np.isin(h,[0,9])
        np.testing.assert_array_equal(test['hint_xyz'][:,~trunk],control['hint_xyz'][:,~trunk])
        np.testing.assert_allclose(test['hint_xyz'][44:],control['hint_xyz'][44:],atol=1e-7,rtol=0)
        assert abs(test['hint_xyz'][:44,trunk]-control['hint_xyz'][:44,trunk]).max()>.01
        def displacement(archive):
            xyz=archive['positions_y_up']
            # Mean outward displacement of pelvis and chest before the foot cue begins.
            return float(100*sign*(xyz[4:48,[0,9],0]-xyz[0,[0,9],0]).mean())
        rows.append(dict(side=side,seed=a['seed'],index=a['batch_index'],control_cm=displacement(control),
                         early_cm=displacement(test)))
assert len(rows)==24 and len({r['index'] for r in rows})==24
candidates=json.loads((HERE/'omni-advance-excerpts/screen.json').read_text())['candidates']
rigs={p.parent.parent.name:Path(json.loads(p.read_text())['rig']) for p in BASE.glob('*/*/report.json')}
delta=np.array([r['early_cm']-r['control_cm'] for r in rows])
result=dict(measure='Mean outward pelvis and chest displacement from frame zero, 0.20 <= t < 2.40 s, cm.',
            matched_pairs=len(rows),pairs_with_greater_advance=int((delta>0).sum()),median_difference_cm=float(np.median(delta)),
            mean_difference_cm=float(delta.mean()),counts={},rows=rows,
            level_shoe_start={build:screen(rig,candidates) for build,rig in rigs.items()})
for bank in ['omni-trunk','omni-trunk-excerpts','omni-advance','omni-advance-excerpts']:
    record=json.loads((HERE/bank/'screen.json').read_text())
    assert record['proposals']==record['distinct']==24
    result['counts'][bank]=len(record['candidates'])
(HERE/'omni-advance-physics/matched.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k not in ['rows','level_shoe_start']})
