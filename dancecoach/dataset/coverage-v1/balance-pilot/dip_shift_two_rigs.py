"""Check a shared forward source on all three rigs, recording which ones supplied feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from dip_direction_physics import measure_direction, test
from dip_guided_balance import read
from dip_physics import qualified_rigs
from dip_repeat_balance import replay
from dip_shift_refined import rank
from omni_alignment import HERE
from omni_replay_guides import digest


def evaluate(job):
    src,rig,build,protocol,parent=job
    if parent is None:
        result=test((src,'forward',build,rig,protocol,False),check_start=True,
                    output_name='fresh-peak-start',minimize_start_peak=True)
        result['planner']='fresh'
    else:
        result=replay((parent,.10,None,src,True,True))
        result.update(source=str(src.relative_to(HERE)),source_sha256=digest(src/'motion.npz'),
                      rig_sha256=digest(rig/'actuated_model.xml'),planner='source-corrected prior plan')
        measure_direction(result,'forward',rig,protocol)
    return result


def run(folder,bank,parents,matrix):
    protocol=read(folder/'protocol.json')
    rows=[r for r in read(parents) if r.get('native')]
    rows.sort(key=lambda r:r['build'])
    builds={r['build'] for r in rows}
    assert builds in ({'mri-small','mri-baseline'},{'mri-small','mri-baseline','mri-large'})
    tag='two-rig' if len(builds)==2 else 'three-rig'
    assert all(r['direction_pass'] and r['native']['action_pass'] for r in rows)
    feedback=parents.parent/'physics'/('contact-feedback-'+Path(rows[0]['source']).name)
    lineage=read(feedback/'lineage.json')
    assert {r['build'] for r in lineage['parents']}==builds
    assert lineage['comparison_sha256']==digest(parents)
    assert read(bank/'request.json')['family_reference_sha256']==lineage['goals_sha256']==digest(feedback/'goals.npz')
    ranks=[rank(bank,r,protocol) for r in rows]
    candidates=[]
    for matched in zip(*ranks,strict=True):
        a=matched[0]
        assert all((a['source_sha256'],a['source_pass'])==(b['source_sha256'],b['source_pass']) for b in matched)
        peaks={r['build']:v['peak_mm_against_prior_execution'] for r,v in zip(rows,matched,strict=True)}
        candidates.append(dict(source=a['source'],source_sha256=a['source_sha256'],slot=a['slot'],
                               qualifies=a['source_pass'],direction_s=a['in_direction_s'],prior_peak_mm=peaks))
    eligible=[r for r in candidates if r['qualifies']]
    selected=min(eligible,key=lambda r:(max(r['prior_peak_mm'].values()),r['slot'])) if eligible else None
    plan=dict(protocol_sha256=digest(folder/'protocol.json'),parents_sha256=digest(parents),rig_matrix_sha256=digest(matrix),
              model_replay_sha256=digest(bank/'model-replay.json'),candidates=candidates,selected=selected)
    (bank/(tag+'-selection.json')).write_text(json.dumps(plan,indent=2)+'\n')
    results=[]
    if selected:
        src=HERE/selected['source']
        rigs=qualified_rigs(matrix)
        jobs=[(src,rig,build,protocol,None) for build,rig in rigs.items()]
        jobs.extend((src,rigs[r['build']],r['build'],protocol,r['native']) for r in rows)
        with ProcessPoolExecutor(max_workers=5) as pool:
            results=list(pool.map(evaluate,jobs))
    result=dict(selection_sha256=digest(bank/(tag+'-selection.json')),rows=results)
    (bank/(tag+'-physics.json')).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','bank','parents','matrix'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.folder.resolve(),args.bank.resolve(),args.parents,args.matrix)
