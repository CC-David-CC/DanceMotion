"""Check paired state through touchdown and score the final half-second of recovery."""
import argparse
import json
import numpy as np
from score import here, replay

name = 'swing-pitch-pressure-level-flat-hips-brake-center-gated-results.json'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bilateral',action='store_true')
bilateral=parser.parse_args().bilateral
prefixes=('landing-','bilateral-landing-') if bilateral else ('','landing-')
before, after = (json.loads((here/(prefix+name)).read_text()) for prefix in prefixes)
records = []
for original, changed in zip(before,after,strict=True):
    assert (original['scale'],original['stance'])==(changed['scale'],changed['stance'])
    baseline, trial = [here.parents[1]/r['physics']['trial'] for r in (original,changed)]
    metas = [json.loads((f/'report.json').read_text()) for f in (baseline,trial)]
    for key in ('target_sha256','rig_sha256'):
        assert metas[0][key]==metas[1][key]
    when = metas[1]['landing_transfer_s']
    assert when is not None
    with np.load(baseline/'motion.npz') as a, np.load(trial/'motion.npz') as b:
        t=b['time_s']
        np.testing.assert_array_equal(t,a['time_s'])
        prior = t<when
        np.testing.assert_array_equal(a['realized_qpos'][prior],b['realized_qpos'][prior])
        for r,m,data in zip((original,changed),metas,(a,b)):
            q=data['realized_qpos']
            tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
            loads=data['ground_normal_N_left_right_other']
            both=(loads[:,:2]>0).all(axis=1)&(loads[:,2]==0)
            touchdown=np.searchsorted(t,when)
            unsupported=np.flatnonzero(~both[touchdown:])
            first_loss=float(t[touchdown+unsupported[0]]) if len(unsupported) else None
            samples=json.loads((here.parents[1]/r['physics']['trial']/'center.json').read_text())
            final=t>=t[-1]-.5
            upward=bool(np.all(both[final]) and np.max(tilt[final])<=15)
            phys=r['physics']
            side=phys['stance'][r['stance']]
            upright=side['upright_within_15deg']['duration_s'] if 'upright_within_15deg' in side else replay(here.parents[1]/phys['trial'])['stance'][r['stance']]['upright_within_15deg']['duration_s']
            records.append(dict(scale=r['scale'],stance=r['stance'],landing_transfer=m.get('landing_transfer_s'),
                                matched_before_s=when, upright_hold_s=upright,
                                first_loss_after_touchdown_s=first_loss,
                                outward_com_speed_at_touchdown_m_s=(1 if r['stance']=='right' else -1)*samples[touchdown]['speed_m_s'],
                                bilateral_pressure=bool(metas[1] is m and bilateral),
                                first_other_contact_s=r['first_nonsole_load_s'],
                                final_half_second_double_support=bool(both[final].all()),
                                final_half_second_max_pelvis_tilt_deg=float(tilt[final].max()),
                                completed_reference=bool(r['gate']['final_leg_reference_s']>=12),
                                recovered_upright=upward,passed=bool(phys['other_floor_load_frames']==0 and upright>=2 and upward)))
(here/('bilateral-landing-comparison.json' if bilateral else 'landing-comparison.json')).write_text(json.dumps(records,indent=2)+'\n')
