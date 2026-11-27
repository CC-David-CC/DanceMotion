"""Freeze heatmap-only stereo decisions using estimated wrists, calibration and the prior protocol."""
import importlib.util
import hashlib
import argparse
import json
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results-dir',type=Path,default=here)
folder=parser.parse_args().results_dir
root=here.parents[5]
pilot=root/'motiongpt/ensemble-pilot'
sys.path.insert(0,str(pilot))
spec=importlib.util.spec_from_file_location('confidence',pilot/'pair-confidence/observe.py')
confidence=importlib.util.module_from_spec(spec)
spec.loader.exec_module(confidence)
protocol=json.loads((here.parent/'protocol.json').read_text())
for path in sorted(folder.glob('pred-*.npz')):
    _,seed,shirt=path.stem.split('-')
    cams=json.loads((here.parent/seed/'cameras.json').read_text())['views']
    matrices=[]
    for v in ('front','oblique'):
        c=cams[v];m=np.asarray(c['projection'])@np.asarray(c['world_to_camera'])
        w,h=c['resolution']
        matrices.append(np.stack([(m[...,0,:]+m[...,3,:])*w/2,(m[...,3,:]-m[...,1,:])*h/2,m[...,3,:]],axis=-2))
    with np.load(path) as predictions:
        wrists=predictions['xy'][:,:,4 if seed=='470' or seed.startswith('left') else 5]
        usable=predictions['usable'] if 'usable' in predictions else np.ones(wrists.shape[1],dtype=bool)
    rows=[]
    for i,points in enumerate(wrists.transpose(1,0,2)):
        result=confidence.geometry([matrices[0],matrices[1][i]],points.astype(float),protocol['pixel_noise_sd']) if usable[i] else None
        row=dict(tick=i,pixels=points.tolist(),accepted=[])
        if result is not None:
            xyz,err,sd=result
            row.update(world_m=xyz,max_reprojection_px=err,sensitivity_m=sd,accepted=[
                rule['name'] for rule in protocol['rules'] if confidence.accept(rule,err,sd)])
        rows.append(row)
    (folder/f'decisions-{seed}-{shirt}.json').write_text(json.dumps(dict(rows=rows,
        prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),separators=(',',':'),allow_nan=False)+'\n')
