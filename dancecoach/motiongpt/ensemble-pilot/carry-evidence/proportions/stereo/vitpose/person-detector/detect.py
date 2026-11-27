"""Propose person boxes in the two original camera streams without reference data."""
from pathlib import Path
import argparse
import hashlib,json
from PIL import Image
import torch,torchvision
from torchvision.transforms.functional import pil_to_tensor
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights,keypointrcnn_resnet50_fpn

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--extension',choices=('png','jpg'),default='png')
parser.add_argument('--expected-count',type=int,default=404)
args=parser.parse_args()
weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
model=keypointrcnn_resnet50_fpn(weights=weights).eval().cuda()
manifest=[]
rows=[]
with torch.inference_mode():
    for path in sorted(Path('rgb').glob('*/*/*.'+args.extension)):
        case,view,file=path.relative_to('rgb').parts
        with Image.open(path) as im:
            rgb=pil_to_tensor(im.convert('RGB')).cuda().float()/255
        result=model([rgb])[0]
        boxes=[]
        people=[]
        for label,score,box,pose in zip(result['labels'].tolist(),result['scores'].tolist(),result['boxes'].tolist(),result['keypoints'].tolist(),strict=True):
            if label!=1:continue
            x,y,r,b=box
            people.append(dict(score=score,box=box,points=[p[:2] for p in pose]))
            if score>=0.8:boxes.append([x,y,r-x,b-y])
        key=dict(case=case,view=view,tick=int(path.stem))
        rows.append(dict(**key,people=people))
        manifest.append(dict(**key,path=str(path.relative_to('rgb')),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),boxes=boxes))
assert len(rows)==args.expected_count
checkpoint=Path(torch.hub.get_dir())/'checkpoints'/weights.url.split('/')[-1]
Path('native.json').write_text(json.dumps(dict(rows=rows,torchvision=torchvision.__version__,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()),separators=(',',':')))
Path('boxes.json').write_text(json.dumps(manifest,separators=(',',':'))+'\n')
