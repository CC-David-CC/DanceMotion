"""Compare availability at the exact same instants against original and diagonal camera evidence."""
from collections import Counter
from pathlib import Path
import json
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
summary={}
for label,folder in [('original',here.parent),('diagonal',here)]:
    scores=read(folder/'scores.json')['results']
    vis=read(folder/'visibility.json')
    detail=read(folder/'scored.json')
    summary[label]={}
    for case,score in scores.items():
        x=score['crossing_tick']
        counts={}
        for i,actor in enumerate(score['performances']):
            records=[r for r in vis[case] if r['subject']==i and r['view']=='orbit']
            assert len(records)==11
            blocked=[sum(owner==1-i for owner in r['first_surface']) for r in records]
            ids=[k for k,s in score['initial_reference_ids'].items() if s==i]
            outcomes=Counter(r['outcome'] for r in detail if r['case']==case and r['track'] in ids and abs(r['tick']-x)<=5)
            counts[actor]=dict(all_four_blocked_ticks=blocked.count(4),any_peer_blocked_ticks=sum(n>0 for n in blocked),
                 reference_matched_both_views=score['opportunities_near_crossing'][str(i)]['both_visible'],
                 correct_unanchored_pairs=score['opportunities_near_crossing'][str(i)]['both_correct_pair'],
                 anchored_track=ids,anchored_pair_outcomes=outcomes)
        summary[label][case]=counts
(here/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
