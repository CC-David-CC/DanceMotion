"""Use the same absolute and proportion-normalized balance checks for either proposal bank."""
import argparse
import json
from screen import HERE, evaluate

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('bank')
a=p.parse_args()
root=HERE/a.bank
rows=[evaluate(f.parent,f.parents[1].name.split('-')[0]) for f in sorted(root.glob('*/*/generation.json'))]
if not rows:
    raise ValueError("Empty proposal bank")
result=dict(proposals=len(rows),distinct=len({r['pose_sha256'] for r in rows}),
            candidates=[r['path'] for r in rows if r['passes_both']],rows=rows)
(root/'screen.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['proposals'],len(result['candidates']))
