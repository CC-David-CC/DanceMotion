"""Compare the same four typed requests before and after adding registered leg targets."""
from hashlib import sha256
import json
import numpy as np
import mujoco as mj

from omni_alignment import HERE
from world_reference import reference


def main():
    banks=[HERE/n for n in ['dart-typed-wave-63','dart-typed-leg-63']]
    meta=[json.loads((b/'manifest.json').read_text()) for b in banks]
    for key in ('seed','samples_per_prompt','actions','planted_steps','rig_prefix_sha256','ease_arm_guide','arm_guide_sha256','denoiser_sha256','vae_sha256'):
        assert meta[0][key]==meta[1][key]
    rig_file=HERE/'dart-leg-geometry.npz'
    assert sha256(rig_file.read_bytes()).hexdigest()==meta[1]['leg_rig_sha256']
    with np.load(rig_file) as f:
        model=mj.MjModel.from_xml_path(str(f['rig']))
    rows=[]
    for first in sorted(banks[0].glob('right-wave/*/generation.json')):
        inputs=[first,banks[1]/first.relative_to(banks[0])]
        a,b=[json.loads(p.read_text()) for p in inputs]
        assert all(a[key]==b[key] for key in ('block_prompts','prompt','seed','batch_index','frames','fps'))
        variants=[]
        for p in inputs:
            with np.load(p.with_name('motion.npz')) as f:
                raw=f['positions_y_up']
                _,reg=reference(model,raw,a['fps'])
            travel=np.linalg.norm(reg[:,[7,8,10,11]]-reg[:1,[7,8,10,11]],axis=2)
            variants.append(float(100*travel.max()))
        rows.append(dict(sample=a['batch_index'],before_max_foot_travel_cm=variants[0],after_max_foot_travel_cm=variants[1]))
    assert len(rows)==4
    result=dict(rig='mri-baseline',guide_check='dart-leg-validation.json',rows=rows)
    (HERE/'dart-leg-comparison.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
