"""Compare a shared 650 Ns/m damping candidate to the audited 675 Ns/m controller."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from functools import partial
import json

from audit_com_support import audit
from score_proportioned_basics import builds, root, sources, suite, trial

flags = ['--arm-gravity', '--reach-aware-ankles', '--reach-aware-lean', '--quadratic-lean-taper']


def compare(control, damping=650, velocity=0., preview_ms=0):
    skill, build = control['skill'], control['build']
    folder=(root/control['trial']).parent
    row = trial((skill, folder, build, damping, 'quadratic-lean', 1., 0., False), arm_velocity=velocity, arm_preview_ms=preview_ms)
    assert row['rig_sha256'] == control['rig_sha256'] and row['source_sha256'] == control['source_sha256']
    inputs = dict(row, trajectory=row['trial'] + '/motion.npz', realized=row['movement'],
                  sole_support_all=row['sole_only_frames'] == row['frames'])
    result = audit(inputs, flags + ['--arm-preview-ms',str(preview_ms)] + (['--arm-velocity', str(velocity)] if velocity else []))
    return dict(candidate=row, step_audit=result)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm-velocity',type=float,help='Test velocity feedforward at the baseline damping of 675.')
    parser.add_argument('--distinct-candidates',action='store_true',
                        help='Compare both controllers on the existing distinct-candidate motion archive.')
    parser.add_argument('--arm-preview-ms',type=int,default=0,help='Compare prerecorded arm target preview with the same velocity setting without preview.')
    args=parser.parse_args()
    if args.arm_preview_ms<0:
        parser.error('Preview duration must be nonnegative.')
    velocity=args.arm_velocity
    if args.distinct_candidates and velocity is None:
        parser.error('--distinct-candidates requires --arm-velocity')
    if velocity is not None and not 0 < velocity <= 1:
        parser.error('--arm-velocity must be positive and at most one')
    damping=650 if velocity is None else 675
    if args.distinct_candidates:
        archive=root.parent/'site/6/proportioned-basics-d675-distinct-quadratic-lean.json'
        controls=json.loads(archive.read_text())['trials']
        assert len(controls)==6 and len({r['source_sha256'] for r in controls})==3
    else:
        controls = json.loads((suite/'clearance-bank/arm-reference-results.json').read_text())
        controls = [p['chest'] for p in controls if p['group']=='development']
        assert {(r['skill'],r['build']) for r in controls} == {(s,b) for s in sources for b in builds}
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(partial(compare,damping=damping,velocity=velocity or 0.,preview_ms=args.arm_preview_ms), controls))
        if args.distinct_candidates or args.arm_preview_ms:
            for result,baseline in zip(results,pool.map(partial(compare,damping=damping,velocity=(velocity or 0.) if args.arm_preview_ms else 0.),controls),strict=True):
                result['baseline']=baseline['candidate']
                result['baseline_step_audit']=baseline['step_audit']
    suffix='' if velocity is None else f'-velocity{velocity}'
    if args.arm_preview_ms:
        suffix+=f'-preview{args.arm_preview_ms}ms'
    if args.distinct_candidates:
        suffix+='-distinct'
    (suite/f'chest-relative-d{damping}{suffix}-step-support.json').write_text(json.dumps(results,indent=2)+'\n')
