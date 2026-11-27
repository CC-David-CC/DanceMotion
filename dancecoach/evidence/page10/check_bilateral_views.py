"""Measure the effect of substituting exact arm projections in one camera at a time."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from bilateral_tracker import root, folder, views, cameras, truth, project, events, reconstruct

from infer_wave_tracker import wave_crossings

parser = ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path,default=folder/'normalized/mixed-builds')
source = parser.parse_args().source
runs = json.loads((source/'results.json').read_text())
report = {}
for name,row in runs['trials'].items():
    cams = cameras(root/row['camera'])
    ref = truth(root/row['trial'])
    exact = {v: project(ref,cams[v]) for v in views}
    with np.load(source/row['prediction']) as data:
        predicted = {v: data[v] for v in views}
    cases = {}
    for label,replaced in [('observed',()),('exact_front',('front',)),('exact_oblique',('oblique',)),('exact_both',views)]:
        pixels = {v: exact[v] if v in replaced else predicted[v] for v in views}
        xyz = reconstruct(pixels,cams)
        scores = events(xyz,pixels)
        if label=='exact_both':
            np.testing.assert_allclose(xyz,ref,atol=1e-8)
        cases[label] = {s:dict(cycles=r['complete_cycles'],threshold_m=r['threshold_m'],
                               crossing_frames=[i['excursion_frames'] for i in r['intervals']])
                        for s,r in scores.items()}
    report[name] = dict(cases=cases,mean_wrist_px_left_right={
        v: np.linalg.norm(predicted[v]-exact[v],axis=2)[:,[2,5]].mean(0).tolist() for v in views})
    # Hold the predicted excursion threshold fixed while exchanging height gates or paths.
    with np.load(source/row['prediction']) as data:
        observed = data['xyz']
    components = {}
    for side, shoulder in [('left',0),('right',3)]:
        elbow, wrist = shoulder+1, shoulder+2
        gates = {}
        paths = {}
        for label, xyz, pixels in [('observed', observed, predicted),('exact', ref, exact)]:
            gate = xyz[:,wrist,2] > xyz[:,shoulder,2]
            for v in views:
                gate &= pixels[v][:,wrist,1] < pixels[v][:,shoulder,1]
            gates[label] = gate
            paths[label] = xyz[:,wrist,0] - xyz[:,elbow,0]
        threshold = cases['observed'][side]['threshold_m']
        components[side] = {
            gate+'_gate_'+path+'_path': sum(len(f)//2 for _,f in wave_crossings(trace,mask,threshold))
            for gate,mask in gates.items() for path,trace in paths.items()}
    report[name]['components_at_observed_threshold'] = components
    print(name,[(k,v['left']['cycles'],v['right']['cycles']) for k,v in cases.items()])
(source/'view-substitutions.json').write_text(json.dumps(report,indent=2)+'\n')
