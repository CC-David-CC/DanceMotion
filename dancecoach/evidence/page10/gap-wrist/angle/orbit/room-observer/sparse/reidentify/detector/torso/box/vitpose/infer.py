"""Run offline on RGB and the frozen box manifest, before stereo association or scoring."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from PIL import Image
import torch,transformers
from transformers import VitPoseImageProcessor,VitPoseForPoseEstimation

import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--model',type=Path,default=Path('model'))
parser.add_argument('--inputs',type=Path,default=Path('../../inputs'))
parser.add_argument('--boxes',type=Path,default=Path('../boxes.json'))
args=parser.parse_args()
folder=args.model
processor=VitPoseImageProcessor.from_pretrained(folder,local_files_only=True)
model=VitPoseForPoseEstimation.from_pretrained(folder,local_files_only=True).cuda().eval()
manifest=args.boxes
records=json.loads(manifest.read_text())
rows=[];heatmaps={}
start=time.monotonic()
with torch.inference_mode():
    for item in records:
        path=args.inputs/item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        take,app,view,file=Path(item['path']).parts
        people=[]
        if item['box']:
            x,y,x2,y2=item['box']
            boxes=[[[x,y,x2-x,y2-y]]]
            with Image.open(path) as im:
                inputs=processor(images=im.convert('RGB'),boxes=boxes,return_tensors='pt')
            output=model(**inputs.to('cuda'))
            heatmaps[item['path']]=output.heatmaps[0].cpu().numpy().copy()
            pose=processor.post_process_pose_estimation(output,boxes=boxes)[0][0]
            assert pose['labels'].tolist()==list(range(17))
            people.append(dict(box=item['box'],keypoints=pose['keypoints'].tolist(),keypoint_scores=pose['scores'].tolist()))
        rows.append(dict(take=take,appearance=app,view=view,tick=int(file[6:10])-1,supplied=people,sha256=item['sha256']))
np.savez_compressed('heatmaps.npz',**heatmaps)
Path('detections.json').write_text(json.dumps(dict(rows=rows,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    model_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()},
    torch=torch.__version__,transformers=transformers.__version__,elapsed_s=time.monotonic()-start),separators=(',',':'))+'\n')
