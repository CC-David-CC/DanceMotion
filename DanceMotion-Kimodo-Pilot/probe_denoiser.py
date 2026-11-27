"""Offline empty-prompt GPU diagnostic. Separate from the text-conditioned pilot outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import kimodo
from kimodo import load_model
from kimodo.tools import disable_tf32, seed_everything
from generate_sources import MODEL_ID, _checkpoint_provenance, _package_provenance, _skeleton, _validate_motion


class EmptyCondition(torch.nn.Module):
    def forward(self, texts):
        if any(text.strip() for text in texts):
            raise ValueError("This probe only supports an empty condition")
        return torch.zeros((len(texts),1,4096),device="cuda"), [0]*len(texts)


def main(out):
    software = _package_provenance(kimodo)
    disable_tf32()
    model,name = load_model(MODEL_ID,device="cuda",text_encoder=EmptyCondition(),return_resolved_name=True)
    skeleton = _skeleton(model)
    report = dict(condition="empty prompt with zero text features",device=torch.cuda.get_device_name(),
                  fps=float(model.fps),software=software,checkpoint=_checkpoint_provenance(name),clips=[])
    out.mkdir(parents=True,exist_ok=True)
    frames=round(model.fps*4)
    for seed in (261126001,261126002):
        seed_everything(seed,deterministic=True)
        with torch.inference_mode():
            batch=model(prompts="",num_frames=frames,num_denoising_steps=50,num_samples=1,
                        multi_prompt=False,constraint_lst=[],cfg_type="separated",cfg_weight=[2.,2.],
                        return_numpy=True,first_heading_angle=0.,post_processing=True)
        arrays={k:np.asarray(v)[0] for k,v in batch.items()}
        checks,_=_validate_motion(arrays,skeleton,frames)
        root=arrays["root_positions"]
        np.savez_compressed(out/f"empty-{seed}.npz",**arrays)
        report["clips"].append(dict(seed=seed,frames=frames,checks=checks,
                                    root_travel_m=float(np.linalg.norm(np.diff(root,axis=0),axis=-1).sum())))
    report["peak_allocated_gpu_bytes"]=torch.cuda.max_memory_allocated()
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"skeleton.json").write_text(json.dumps(skeleton,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
