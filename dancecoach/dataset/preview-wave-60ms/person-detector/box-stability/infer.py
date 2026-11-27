from pathlib import Path
import json,hashlib,sys
from PIL import Image
import torch,transformers
from transformers import VitPoseImageProcessor,VitPoseForPoseEstimation

modeldir=Path(sys.argv[1])
processor=VitPoseImageProcessor.from_pretrained(modeldir,local_files_only=True)
model=VitPoseForPoseEstimation.from_pretrained(modeldir,local_files_only=True).cuda().eval()
rows=[]
with torch.inference_mode():
    for item in json.loads(Path('boxes.json').read_text()):
        path=Path('rgb')/item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        boxes=item['boxes']
        poses=[]
        if boxes:
            with Image.open(path) as im:
                inputs=processor(images=im.convert('RGB'),boxes=[boxes],return_tensors='pt')
            result=model(**inputs.to('cuda'))
            for p in processor.post_process_pose_estimation(result,boxes=[boxes])[0]:
                assert p['labels'].tolist()==list(range(17))
                poses.append(dict(points=p['keypoints'].tolist(),scores=p['scores'].tolist()))
        assert len(poses)==len(boxes)
        rows.append(dict(case=item['case'],view=item['view'],tick=item['tick'],poses=poses))
Path('predictions.json').write_text(json.dumps(dict(rows=rows,model_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in modeldir.iterdir() if p.is_file()},manifest_sha256=hashlib.sha256(Path('boxes.json').read_bytes()).hexdigest(),torch=torch.__version__,transformers=transformers.__version__),separators=(',',':'))+'\n')
