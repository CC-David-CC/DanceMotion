"""Compare paired generator outputs and their independently simulated performances."""
import json
from pathlib import Path
from hashlib import sha256

import numpy as np

HERE = Path(__file__).resolve().parent
CONTROL = HERE/'dip-dense-180'
EXPERIMENT = HERE/'dip-chest-head'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def samples():
    scores = [read(bank/'screen.json') for bank in (CONTROL, EXPERIMENT)]
    screens = [{Path(row['path']).relative_to(bank.name):row for row in score['rows']}
               for bank, score in zip((CONTROL,EXPERIMENT),scores)]
    assert len(screens[0])==48 and screens[0].keys()==screens[1].keys()
    corrected_hash=read(HERE/'dip-feedback-guides/roundtrip.json')['guides_sha256']
    assert corrected_hash==digest(HERE/'dip-feedback-guides/guides.npz')
    with np.load(CONTROL/'prefix.npz') as a, np.load(EXPERIMENT/'prefix.npz') as b:
        for field in a:
            np.testing.assert_array_equal(a[field],b[field])
    replay={r['clip']:r for r in read(EXPERIMENT/'model-replay.json')['rows']}
    errors=[[],[]]
    for path in screens[0]:
        a,b=[read(bank/path/'generation.json') for bank in (CONTROL,EXPERIMENT)]
        for field in ('checkpoint_sha256','config_sha256','encoder_files','stats','prefix_sha256','block_prompts',
                      'latent_updates_per_block','cfg','seed','batch_index','batch_size','fps','frames'):
            assert a[field]==b[field],field
        assert b['torso_guide_sha256']==corrected_hash
        p=EXPERIMENT/path/'motion.npz'
        assert replay[str(path)]['sha256']==digest(p)
        with np.load(CONTROL/path/'motion.npz') as old, np.load(p) as new:
            np.testing.assert_array_equal(old['guided_path'],new['guided_path'][:,:5])
            np.testing.assert_array_equal(old['final_step_latents'][0,0],new['final_step_latents'][0,0])
            slots=new['guided_slots']
            np.testing.assert_array_equal(slots,[0,7,8,10,11,9,15])
            for store,record in zip(errors,(old,new)):
                store.append(np.linalg.norm(record['positions_y_up'][:,slots]-new['guided_path'],axis=2))
    results=[]
    for bank,score,dist in zip((CONTROL,EXPERIMENT),scores,errors):
        err=np.asarray(dist)
        rms=100*np.sqrt(np.mean(err**2,axis=(0,1)))
        results.append(dict(bank=bank.name,clips=score['proposals'],raw_balance_pass=len(score['candidates']),
                            guided_joint_rms_cm=dict(zip(('pelvis','left_ankle','right_ankle','left_toe','right_toe','chest','head'),rms.tolist()))))
    return results


if __name__=='__main__':
    print(json.dumps(samples(),indent=2))
