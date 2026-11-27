"""Verify matched dynamics before descent and the completed hold, touchdown and recovery."""
import json
import numpy as np
from score import here, digest

stem='bilateral-landing-swing-pitch-pressure-level-flat-hips-brake-center-gated-results.json'
baseline, early=[json.loads((here/(prefix+stem)).read_text()) for prefix in ('','early-')]
summary=[]
for a,b in zip(baseline,early,strict=True):
    assert (a['stance'],a['scale'])==(b['stance'],b['scale'])
    old,new=[here.parents[1]/row['physics']['trial'] for row in (a,b)]
    ref,report=[json.loads((folder/'report.json').read_text()) for folder in (old,new)]
    for k in ('rig_sha256','target_sha256'):
        assert ref[k]==report[k]
    assert digest(new/'motion.npz')==b['physics']['motion_sha256']
    with np.load(old/'motion.npz') as x,np.load(new/'motion.npz') as y:
        t=y['time_s']
        pre=t<report['anticipated_s']
        np.testing.assert_array_equal(x['time_s'],t)
        np.testing.assert_array_equal(x['realized_qpos'][pre],y['realized_qpos'][pre])
        loads=y['ground_normal_N_left_right_other']
        q=y['realized_qpos']
        tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
        double=(loads[:,:2]>0).all(axis=1)&(loads[:,2]==0)
        share=loads[:,int(b['stance']=='right')]/loads[:,:2].sum(1)
        final=t>=t[-1]-.5
        upright=b['physics']['stance'][b['stance']]['upright_within_15deg']
        touchdown=report['landing_transfer_s']
        match=np.flatnonzero(double & (t>=touchdown))[0]
        last_loss=np.flatnonzero(~double)[-1]
        assert (t[-1]-t[match]>.5 and t[match]>upright['interval_s'][1]
                and upright['duration_s']>=2 and double[final].all() and max(tilt[final])<15
                and b['physics']['other_floor_load_frames']==0 and b['gate']['final_leg_reference_s']>=12
                and b['physics']['stance'][b['stance']]['physics_pass'])
        summary.append(dict(stance=b['stance'],scale=b['scale'],source_sha256=report['target_sha256'],
                            motion_sha256=b['physics']['motion_sha256'],trial=b['physics']['trial'],
                            advance_begins_s=report['anticipated_s'],hold=upright,touchdown_s=touchdown,
                            continuous_double_support_from_s=float(t[last_loss+1]),
                            final_stance_share_range= [float(share[final].min()),float(share[final].max())],
                            final_max_pelvis_tilt_deg=float(tilt[final].max()),
                            final_root_height_m=float(q[-1,2]),frames=len(t),completed_s=float(t[-1])))
(here/'recovery-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
