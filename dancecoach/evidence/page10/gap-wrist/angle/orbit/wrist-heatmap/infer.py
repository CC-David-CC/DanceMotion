"""Infer six image-plane arm landmarks from one square 320 px camera panel."""
import argparse
import json
from pathlib import Path
import cv2
import torch
from model import ArmHeatmaps,decode
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('image',type=Path)
p.add_argument('--weights',type=Path,default=Path(__file__).with_name('arm-heatmaps.pt'))
args=p.parse_args()
pixels=cv2.imread(str(args.image),cv2.IMREAD_GRAYSCALE)
if pixels is None or pixels.shape!=(320,320):p.error('Expected a readable 320 by 320 camera image.')
model=ArmHeatmaps()
model.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True))
model.eval()
image=torch.from_numpy(cv2.resize(pixels,(160,160),interpolation=cv2.INTER_AREA)).float()[None,None]/255
with torch.inference_mode():
    xy=decode(model(image))[0].tolist()
names=['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
print(json.dumps(dict(zip(names,xy)),indent=2))
