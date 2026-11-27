"""Repeat the two previously selected paired trials, including source-screen failures."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from dip_physics import HERE, simulate

if __name__=='__main__':
    control=HERE/'dip-physics-180'
    root=HERE/'dip-torso-physics'
    root.mkdir(exist_ok=True)
    rows=json.loads((control/'verification.json').read_text())
    screen=json.loads((HERE/'dip-chest-head/screen.json').read_text())
    source_pass=set(screen['candidates'])
    jobs=[]
    for old in rows:
        name=Path(old['source'])
        source=HERE/'dip-chest-head'/name.parent.name/name.name
        folder=HERE/old['native']['trial']
        rig=Path(json.loads((folder/'report.json').read_text())['rig'])
        jobs.append((root,old['build'],rig,source))
    with ProcessPoolExecutor(max_workers=6) as pool:
        new=list(pool.map(simulate,jobs))
    for row,old in zip(new,rows,strict=True):
        assert row['rig_sha256']==old['rig_sha256'] and Path(row['source']).name==Path(old['source']).name
        row['source_gate_pass']=row['source'] in source_pass
        row['paired_control']=old['native']['trial']
    (root/'verification.json').write_text(json.dumps(new,indent=2)+'\n')
