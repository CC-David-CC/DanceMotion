"""Generate and independently decode fresh guided DART examples for each basic prompt."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

CASES = [
    ('stand','Stand still with your arms down.','dart-upright-61/stand/261140061-00'),
    ('raise-left','Stand in place. Raise your left hand above your head, then lower it.','dart-native-60/raise-left/261140060-02'),
    ('raise-right','Stand in place. Raise your right hand above your head, then lower it.','dart-phased-60/raise-right/261140060-05'),
    ('open-arms','Stand in place. Open both arms to the sides, then return them to your sides.','dart-phased-60/open-arms/261140060-00'),
    ('right-wave','Stand in place and wave your right hand twice.','dart-wave-61/right-wave/261140061-15'),
]


def generate(case):
    index,(action,prompt,guide)=case
    bank=Path('dart-basic-65-'+action)
    args=[sys.executable,'dart_rollout_basic.py',str(bank),'--prompt',prompt,'--action',action,
          '--seed',str(261140065+index),'--samples','4','--planted-steps','240','--upright',
          '--rig-prefix','dart-rig-prefix.npz','--arm-guide',guide+'/motion.npz',
          '--ease-arm-guide','--leg-rig','dart-leg-geometry.npz']
    # A complete verified bank can be reused on retry. A partial bank is retained for inspection.
    if not (bank/'manifest.json').exists():
        with bank.with_suffix('.log').open('a') as log:
            subprocess.run(args,check=True,stdout=log,stderr=log)
    meta=json.loads((bank/'manifest.json').read_text())
    assert meta['seed']==261140065+index and meta['actions']==[action] and meta['arm_guide']==guide+'/motion.npz'
    subprocess.run([sys.executable,'dart_decode_check.py',bank],check=True)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(generate,enumerate(CASES)))
