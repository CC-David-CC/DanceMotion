"""Verify the matched sampling conditions and summarize balance scores on the original clock."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
banks=['dip-full','dip-phased','dip-target-control','dip-foot-targets','dip-dense-60','dip-dense-180']


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    rows=[]
    control={}
    for bank in banks:
        root=HERE/bank
        full=read(root/'screen.json')
        cut=read(HERE/(bank+'-excerpts')/'screen.json')
        assert full['distinct']==cut['distinct']==full['proposals']==cut['proposals']==48
        dense=bank.startswith('dip-dense')
        replay=read(root/'model-replay.json') if dense else None
        if dense:
            assert replay['blocks']==240
            hashes={r['clip']:r['sha256'] for r in replay['rows']}
        ends=[]
        guides=[]
        wrists_by_side={side:[] for side in ("left","right")}
        for score in full['rows']:
            p=HERE/score['path']
            info=read(p/'generation.json')
            key=info['seed'],info['batch_index']
            shared=[info[k] for k in ['prefix_sha256','encoder_files','stats','batch_size','steps','cfg','fps','frames']]
            if bank==banks[0]:
                control[key]=shared
            assert control[key]==shared and info['prefix_sha256']==digest(HERE/'solved-guides/guides.npz')
            with np.load(p/'motion.npz') as z:
                xyz=z['positions_y_up']
                assert xyz.shape==(200,22,3) and sha256(xyz.tobytes()).hexdigest()==score['pose_sha256']
                wrists = xyz[:,[20,21]]-xyz[:,[16,17]]
                wrists_by_side[score['absolute']['stance']].append(wrists)
                if 'toe_endpoints_m' in z:
                    ends.append(np.linalg.norm(xyz[39::40,[10,11],:]-z['toe_endpoints_m'],axis=-1))
                if dense:
                    assert hashes[str(p.relative_to(root))]==digest(p/'motion.npz')
                    guides.append(np.linalg.norm(xyz[:,z['guided_slots']]-z['guided_path'],axis=-1))
        for collection in (full,cut):
            assert {r['path'] for r in collection['rows'] if r['passes_both']}==set(collection['candidates'])
        summary=dict(bank=bank,proposed=48,raw={side:sum(r['passes_both'] for r in full['rows'] if r['absolute']['stance']==side) for side in ('left','right')},
                     fixed_one_second_cut=len(cut['candidates']),max_hold_s=max(r['absolute']['hold']['duration_s'] for r in full['rows']),
                     median_max_stance_travel_cm=100*float(np.median([r['absolute']['max_stance_travel_m'] for r in full['rows']])))
        if ends:
            summary['endpoint_rms_cm']=100*float(np.sqrt(np.mean(np.square(ends))))
        if guides:
            summary['dense_five_joint_rms_cm']=100*float(np.sqrt(np.mean(np.square(guides))))
            summary['replayed_windows']=replay['blocks']
            summary['replayed_positions_max_difference_m']=replay['max_joint_difference_m']
        wrist_variation={}
        for side, wrists in wrists_by_side.items():
            pairs = [np.sqrt(np.mean(np.sum((a-b)**2,axis=-1))) for i,a in enumerate(wrists) for b in wrists[:i]]
            wrist_variation[side]=100*float(np.median(pairs))
        summary['median_pairwise_shoulder_relative_wrist_rms_cm']=wrist_variation
        rows.append(summary)
    (HERE/'dip-comparison.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
