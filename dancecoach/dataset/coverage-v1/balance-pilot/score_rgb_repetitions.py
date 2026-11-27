"""Compare a frozen RGB event count with independently measured MuJoCo hold intervals."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def evaluate(observed, reference):
    spans=observed.get('raw_intervals_s',[])
    matches=[]
    for start,end in reference:
        overlaps=[max(0.,min(end,b)-max(start,a)) for a,b in spans]
        matches.append([i for i,overlap in enumerate(overlaps) if overlap>0])
    groups=[]
    for i in range(len(spans)):
        if i==0 or observed['intervening_returns'][i-1]:
            groups.append([])
        groups[-1].append(i)
    group_matches=[sorted({j for j,group in enumerate(groups) if set(group).intersection(ids)}) for ids in matches]
    available_ticks={int(tick) for tick in observed["heights_m"]}
    timing=[]
    for (start,end),ids in zip(reference,matches):
        # Integrate only observed spans inside the hold, including gaps in a grouped event.
        covered=0.
        cursor=start
        for i in sorted(ids,key=lambda i:spans[i][0]):
            a,b=spans[i]
            covered+=max(0.,min(end,b)-max(cursor,a))
            cursor=max(cursor,min(end,b))
        first=math.ceil(start*5-1e-9)
        last=math.floor(end*5+1e-9)
        ticks=range(first*10,(last+1)*10,10)
        timing.append(dict(expected_height_samples=len(ticks),
                           available_height_samples=sum(tick in available_ticks for tick in ticks),
                           reference_duration_s=end-start,observed_overlap_s=covered,
                           reference_coverage_fraction=covered/(end-start)))
    expected=[[j] for j in range(len(reference))]
    return dict(reported_count=observed['count'],abstained=observed['count'] is None,
                reason=observed.get('reason'),reference_count=len(reference),
                count_correct=observed['count']==len(reference),
                reference_to_observed_groups=group_matches,
                distinct_evidence_for_each=group_matches==expected and len(groups)==len(reference),
                reference_s=reference,observed_s=spans,hold_coverage=timing)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    results=[]
    for item in json.loads((args.root/'native-support.json').read_text()):
        folder=args.root/'camera-captures'/item['size']/'observer'
        if item['size']=='large':
            continue
        for filename,views in [('count.json',['Fixed','LowDolly','Side']),
                               ('fixed-lowdolly-count.json',['Fixed','LowDolly'])]:
            recorded=(folder/filename).read_bytes()
            row=evaluate(json.loads(recorded),item['upright_clear_holds_s'])
            results.append(dict(size=item['size'],views=views,
                                observer_sha256=hashlib.sha256(recorded).hexdigest(),
                                native_sha256=item['native_sha256'],**row))
    assert len(results)==4
    (args.root/'blind-count-evaluation.json').write_text(json.dumps(results,indent=2)+'\n')
