"""Compare errors on the same twenty motion/build pairs, including failed trials."""
import argparse
import json
from pathlib import Path

site=Path(__file__).resolve().parents[1]/'site/6'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--torso',action='store_true',help='Compare partial torso rotation compensation at original arm gains.')
torso=parser.parse_args().torso
cases=[('baseline',''),('all axes','-torso-comp0.25'),('pitch only','-torso-comp0.25-pitch')] if torso else [
    (1.,''),(1.25,'-arms1.25x'),(1.75,'-arms1.75x')]
rows=[]
for setting,suffix in cases:
    trials=[]
    for group in ('','-transfer','-distinct'):
        file=site/f'proportioned-basics-d675{group}-quadratic-lean{suffix}.json'
        trials.extend(json.loads(file.read_text())['trials'])
    keys={(t['source_sha256'],t['rig_sha256']) for t in trials}
    assert len(keys)==len(trials)==20
    if not suffix:
        baseline_keys=keys
        baseline={(t['source_sha256'],t['rig_sha256']):t for t in trials}
    assert keys==baseline_keys
    rows.append(dict(**{'torso_compensation' if torso else 'arm_gain':setting},passed=sum(t['passed'] for t in trials),trials=len(trials),
        mean_bilateral_wrist_error_arm_lengths=sum(sum(t['mean_wrist_error_arm_lengths'])/2 for t in trials)/len(trials),
        failed=[dict(trial=t['trial'],skill=t['skill'],build=t['build'],action=t['movement']['action_pass'],
                     in_place=t['movement']['in_place'],sole_support=t['sole_only_frames']==t['frames']) for t in trials if not t['passed']]))
    if torso:
        def wrist(t): return sum(t['mean_wrist_error_arm_lengths'])/2
        pairs=[(baseline[t['source_sha256'],t['rig_sha256']],t) for t in trials]
        matched=[(a,b) for a,b in pairs if a['passed'] and b['passed']]
        rows[-1]['trials_with_lower_error']=sum(wrist(b)<wrist(a) for a,b in pairs)
        rows[-1]['both_passed']=len(matched)
        rows[-1]['both_passed_mean_error_baseline']=sum(wrist(a) for a,b in matched)/len(matched)
        rows[-1]['both_passed_mean_error_candidate']=sum(wrist(b) for a,b in matched)/len(matched)
(site/('torso-compensation-comparison.json' if torso else 'wrist-gain-comparison.json')).write_text(json.dumps(dict(scope='Each side and each archived motion/build trial weighted equally. Includes failed trials.',rows=rows),indent=2)+'\n')
for row in rows: print(row.get('arm_gain',row.get('torso_compensation')),row['passed'],row['mean_bilateral_wrist_error_arm_lengths'])
