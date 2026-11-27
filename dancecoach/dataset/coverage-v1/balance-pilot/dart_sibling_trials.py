"""Test all remaining action-positive samples with the same rig installations and controller."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
from dart_double_support import trial


def test(job):
    source,template,output=job
    row=dict(template,source=source)
    result=trial(row,True,True,1.,arm_detail=True,arm_start_sigma=.65,
                 contact_method='native-pressure',output_bank=output)
    result['installation_trial']=template['trial']
    return result


def main(bank):
    samples=json.loads((bank/'action-check.json').read_text())['rows']
    templates=json.loads((bank/'physics.json').read_text())
    jobs=[]
    for r in samples:
        if r['source_pass']:
            for template in templates:
                if Path(template['source']).parent==Path(r['source']).parent and template['source']!=r['source']:
                    out=bank/'sample-trials'/f"{r['index']:02d}"
                    jobs.append((r['source'],template,out))
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(test,jobs))
    (bank/'sibling-physics.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    main(parser.parse_args().bank.resolve())
