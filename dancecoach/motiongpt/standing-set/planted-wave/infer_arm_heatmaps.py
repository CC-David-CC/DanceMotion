"""Batch inference on frozen image-only arrays using the released model bundle."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from model import ArmHeatmaps, decode

model = ArmHeatmaps().cuda().eval()
for path in sorted(Path('.').glob('rgb-*.npz')):
    with np.load(path) as archive:
        images = archive['images']
    estimates = {}
    for branch in (sys.argv[1:] or ['waves', 'mixed']):
        weights = Path(branch+'.pt')
        model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        batches = []
        with torch.inference_mode():
            for start in range(0,len(images),32):
                tensor = torch.from_numpy(images[start:start+32]).cuda()[:,None].float()/255
                batches.append(decode(model(tensor)).cpu().numpy())
        estimates[branch] = np.concatenate(batches)
        estimates[branch+'_sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
    np.savez_compressed('pred-'+path.name[4:], **estimates, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
