from pathlib import Path
import argparse,hashlib,json,time
from PIL import Image
import torch,torchvision
from torchvision.transforms.functional import pil_to_tensor
from torchvision.models.detection import keypointrcnn_resnet50_fpn,KeypointRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.roi_heads import keypointrcnn_inference

parser=argparse.ArgumentParser()
parser.add_argument("--mirror",action="store_true")
mirror=parser.parse_args().mirror
weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
model=keypointrcnn_resnet50_fpn(weights=weights).cuda().eval()
roi=model.roi_heads
start=time.monotonic()
rows=[]
with torch.inference_mode():
    for item in json.loads(Path('boxes.json').read_text()):
        path=Path('..','inputs',item['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        take,app,view,filename=Path(item['path']).parts
        people=[]
        if item['box']:
            with Image.open(path) as image:
                rgb=pil_to_tensor(image.convert('RGB')).cuda().float()/255
            size=rgb.shape[-2:]
            original=torch.tensor([item['box']],device='cuda')
            inputs=[rgb]; supplied=[{'boxes':original}]
            if mirror:
                reflected=original.clone()
                reflected[:,[0,2]]=size[1]-original[:,[2,0]]
                inputs.append(rgb.flip(-1));supplied.append({'boxes':reflected})
            images,targets=model.transform(inputs,supplied)
            features=model.backbone(images.tensors)
            boxes=[t['boxes'] for t in targets]
            pooled=roi.keypoint_roi_pool(features,boxes,images.image_sizes)
            logits=roi.keypoint_predictor(roi.keypoint_head(pooled))
            if mirror:
                swap=[0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]
                logits=(logits[:1]+logits[1:2,swap].flip(-1))/2
            xy,scores=keypointrcnn_inference(logits,boxes[:1])
            restored=model.transform.postprocess([dict(boxes=boxes[0],keypoints=xy[0])],images.image_sizes[:1],[size])[0]
            people.append(dict(box=item['box'],keypoints=restored['keypoints'][0,:,:2].tolist(),keypoint_scores=scores[0][0].tolist()))
        rows.append(dict(take=take,appearance=app,view=view,tick=int(filename[6:10])-1,supplied=people,sha256=item['sha256']))
checkpoint=Path(torch.hub.get_dir())/'checkpoints'/weights.url.split('/')[-1]
output=Path('mirror' if mirror else '.')
output.mkdir(exist_ok=True)
(output/'detections.json').write_text(json.dumps(dict(torch=torch.__version__,torchvision=torchvision.__version__,weights_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),elapsed_s=time.monotonic()-start,rows=rows),separators=(',',':'))+'\n')
