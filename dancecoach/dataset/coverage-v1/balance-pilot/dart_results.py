"""Summarize source screens, model reproduction and actuator trials with their actual denominators."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BANKS=['dart-native-60','dart-phased-60','dart-wave-61','dart-planted-60','dart-rig-planted-60','dart-upright-61','dart-wave-guided-62','dart-wave-eased-62','dart-typed-wave-63','dart-typed-leg-63','dart-typed-leg-64']


def read(path):
    return json.loads(path.read_text())


def main():
    summaries=[]
    trials=[]
    banks=BANKS+[p.name for p in sorted(HERE.glob('dart-basic-65-*')) if p.is_dir() and (p/'action-check.json').exists()]
    for name in banks:
        bank=HERE/name
        meta=read(bank/'manifest.json')
        assert sha256((bank/'dart_rollout.py').read_bytes()).hexdigest()==meta['generator_sha256']
        rows=read(bank/'action-check.json')['rows']
        assert len(rows)==len(meta['actions'])*meta['samples_per_prompt']
        metrics={}
        for action in meta['actions']:
            records=[r for r in rows if r['action']==action]
            drift=[]
            for r in records:
                with np.load(HERE/r['source']/'motion.npz') as f:
                    xy=f['positions_y_up'][:,[7,8,10,11]][:,:,[0,2]]
                drift.append(100*float(np.linalg.norm(xy-xy[0],axis=-1).max()))
            metrics[action]=dict(clips=len(records),source_pass=sum(r['source_pass'] for r in records),
                                 median_max_horizontal_foot_travel_cm=float(np.median(drift)))
        summary=dict(bank=name,actions=metrics,clips=len(rows),seed=meta['seed'],
                     maximum_world_reconstruction_difference_m=max(r['reconstruction_max_m'] for r in rows))
        if (bank/'decoder-replay.json').exists():
            replay=read(bank/'decoder-replay.json')
            assert replay['blocks']==len(rows)*38
            summary.update(verified_decoder_blocks=replay['blocks'],decoder_peak_difference_m=max(r['peak_joint_m'] for r in replay['rows']))
        summaries.append(summary)
        for path in [bank/'physics.json', *sorted(bank.glob('double-support*.json')), bank/'sibling-physics.json']:
            if path.exists():
                for trial in read(path):
                    src=HERE/trial['source']
                    actual=sha256((src/'motion.npz').read_bytes()).hexdigest()
                    assert src.parent.parent==bank and actual==read(src/'generation.json')['sha256']
                    if 'rejection' not in trial:
                        assert actual==trial['source_sha256']
                        assert trial['native_states']==10201 and trial['steps']==10200
                    trials.append(dict(method=path.stem,**trial))
    result=dict(banks=summaries,proposals=sum(r['clips'] for r in summaries),rig_trials=len(trials),
                native_completed=sum('native_states' in t for t in trials),
                planning_rejections=sum('rejection' in t for t in trials),
                qualified_rig_trials=sum(t.get('qualified',False) for t in trials),
                distinct_qualified_source_hashes=sorted({t['source_sha256'] for t in trials if t.get('qualified')}),
                trials=trials)
    (HERE/'dart-results.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    result=main()
    print(result['proposals'],result['rig_trials'],result['qualified_rig_trials'])
