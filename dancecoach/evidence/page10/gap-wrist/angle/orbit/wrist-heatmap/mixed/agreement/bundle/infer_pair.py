"""Two synchronized synthetic 320 px panels, with matching Blender camera matrices in meters."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from model import ArmHeatmaps,decode
from pair_views import intersect

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('front',type=Path)
    parser.add_argument('oblique',type=Path)
    parser.add_argument('cameras',type=Path)
    parser.add_argument('--tick',type=int,default=0,help='Zero-based calibration tick for a moving camera')
    parser.add_argument('--side',choices=('left','right'),default='right')
    args=parser.parse_args()
    if args.tick<0:parser.error('The calibration tick must be nonnegative')
    rig=json.loads(args.cameras.read_text())['views']
    pixels=[];cameras=[]
    for view,path in [('front',args.front),('oblique',args.oblique)]:
        im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if im is None or im.shape!=(320,320):parser.error('Expected two readable 320 by 320 images')
        pixels.append(cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA))
        c=rig[view]
        if c['resolution']!=[320,320]:parser.error('Expected calibration for 320 by 320 images')
        ext=np.array(c['world_to_camera'])
        if ext.ndim==3:
            if args.tick>=len(ext):parser.error('Tick outside the calibrated camera path')
            ext=ext[args.tick]
        m=np.array(c['projection'])@ext
        cameras.append(np.stack([(m[0]+m[3])*160,(m[3]-m[1])*160,m[3]]))
    batch=torch.from_numpy(np.stack(pixels))[:,None].float()/255
    model=ArmHeatmaps().eval()
    estimates=[]
    with torch.inference_mode():
        for weights in ('waves.pt','mixed.pt'):
            model.load_state_dict(torch.load(Path(__file__).with_name(weights),map_location='cpu',weights_only=True))
            estimates.append(decode(model(batch))[:,4 if args.side=='left' else 5].numpy().astype(float))
    delta=np.linalg.norm(estimates[0]-estimates[1],axis=1)
    result=dict(side=args.side,camera_tick=args.tick,model_disagreement_px=delta.tolist(),wrist_world_m=None)
    if np.any(delta>4):
        result['status']='models disagree'
    else:
        mean=np.mean(estimates,axis=0)
        xyz=intersect(cameras,mean)
        result['status']='accepted' if xyz is not None else 'unresolved geometry'
        if xyz is not None:result['wrist_world_m']=xyz.tolist()
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
