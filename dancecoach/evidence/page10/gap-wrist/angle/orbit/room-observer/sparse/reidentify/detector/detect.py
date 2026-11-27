"""Run in a JPEG-only staging directory. Freeze all detections before evaluating geometry."""
from pathlib import Path
import hashlib,json,time
from PIL import Image
import torch,torchvision
from torchvision.transforms.functional import pil_to_tensor
from torchvision.models.detection import keypointrcnn_resnet50_fpn,KeypointRCNN_ResNet50_FPN_Weights

weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
model=keypointrcnn_resnet50_fpn(weights=weights).eval().cuda()
rows=[]
start=time.monotonic()
with torch.inference_mode():
    for path in sorted(Path('inputs').glob('*/*/*/*.jpg')):
        _,take,appearance,view,filename=path.parts
        with Image.open(path) as image:
            rgb=pil_to_tensor(image.convert('RGB')).cuda().float()/255
        native,flip=model([rgb,rgb.flip(-1)])
        def pack(output):
            return [dict(person_score=float(s),box=b.tolist(),keypoints=p[:,:2].tolist(),keypoint_scores=k.tolist())
                    for s,b,p,k in zip(output['scores'],output['boxes'],output['keypoints'],output['keypoints_scores']) if s>=.5]
        rows.append(dict(take=take,appearance=appearance,view=view,tick=int(path.stem.split('-')[1])-1,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),native=pack(native),flip=pack(flip)))
assert rows and len(rows)==len(list(Path('inputs').glob('*/*/*/*.jpg')))
checkpoint=Path(torch.hub.get_dir())/'checkpoints'/weights.url.split('/')[-1]
Path('detections.json').write_text(json.dumps(dict(rows=rows,torch=torch.__version__,torchvision=torchvision.__version__,
    weights=weights.url,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
    elapsed_s=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()),separators=(',',':'))+'\n')
