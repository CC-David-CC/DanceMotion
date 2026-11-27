"""Read the two RGB streams, their camera matrices, frozen weights and the protocol."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import numpy as np
here=Path(__file__).resolve().parent
page=here.parents[2]
root=page.parents[1]
ensemble=root/'motiongpt/ensemble-pilot'
sys.path[:0]=[str(ensemble),str(root/'observer/live-pose'),str(page)]
from serve import MODEL,arm_candidates,mp,vision
from infer_wave_tracker import features,predict
spec=importlib.util.spec_from_file_location('pair_confidence',ensemble/'pair-confidence/observe.py')
confidence=importlib.util.module_from_spec(spec)
spec.loader.exec_module(confidence)

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pinhole(cam):
    m=np.asarray(cam['projection'])@np.asarray(cam['world_to_camera'])
    w,h=cam['resolution']
    return np.stack([w/2*(m[...,3,:]+m[...,0,:]),h/2*(m[...,3,:]-m[...,1,:]),m[...,3,:]],axis=-2)

protocol=json.loads((here/'protocol.json').read_text())
weights=here.parent/'diverse-weights.npz'
sources=dict(kernel_sha256=digest(weights),pose_sha256=digest(MODEL),protocol_sha256=digest(here/'protocol.json'),inputs={})
options=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_poses=2)
with vision.PoseLandmarker.create_from_options(options) as estimator,np.load(weights) as model:
    for seed in protocol['seeds']:
        camera_path=here/str(seed)/'cameras.json'
        cams=json.loads(camera_path.read_text())['views']
        matrices=[pinhole(cams[v]) for v in ('front','oblique')]
        for shirt in protocol['shirt_rgb']:
            folder=here/str(seed)/shirt
            video=folder/'capture.mp4'
            images=features(video)
            preds=predict(images,model)
            # The deployed observer samples much more slowly than the 50 Hz lab capture.
            ticks=np.arange(0,len(images),10)
            raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','select=not(mod(n\\,10))',
                '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'])
            panels=np.frombuffer(raw,np.uint8).reshape(len(ticks),2,320,320,3)
            candidates={}
            for n,tick in enumerate(ticks):
                estimates=[]
                for im in panels[n]:
                    people=arm_candidates(estimator,im)
                    wrist=people[0].get('right_wrist') if len(people)==1 else None
                    estimates.append(np.asarray(wrist)*320 if wrist is not None else None)
                candidates[int(tick)]=estimates
            decisions=[]
            for tick in range(len(images)):
                cameras=[matrices[0],matrices[1][tick]]
                pixels=[preds[v][tick,2] for v in ('front','oblique')]
                methods={'kernel':pixels}
                if tick in candidates:
                    lite=candidates[tick]
                    methods.update(lite=lite,hybrid=[pixels[0],lite[1]])
                for method,points in methods.items():
                    result=None
                    if all(p is not None and np.all((p>=0)&(p<320)) for p in points):
                        result=confidence.geometry(cameras,np.array(points),protocol['pixel_noise_sd'])
                    row=dict(tick=tick,method=method,pixels=[p.tolist() if p is not None else None for p in points],accepted=[])
                    if result is not None:
                        xyz,error,sd=result
                        row.update(world_m=xyz,max_reprojection_px=error,sensitivity_m=sd,accepted=[
                            rule['name'] for rule in protocol['rules'] if confidence.accept(rule,error,sd)])
                    decisions.append(row)
            path=folder/'decisions.json'
            path.write_text(json.dumps(decisions,separators=(',',':'),allow_nan=False)+'\n')
            sources['inputs'][f'{seed}_{shirt}']=dict(camera_sha256=digest(camera_path),video_sha256=digest(video),decisions_sha256=digest(path))
(here/'observer.json').write_text(json.dumps(sources,indent=2)+'\n')
