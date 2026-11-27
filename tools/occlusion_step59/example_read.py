"""Example: unchanged RGB inputs, complete targets and masks in a separate call."""
import argparse
from pathlib import Path
from dm59_common import *
from dm59_supervision import Supervisor
p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--views',type=int,default=1);a=p.parse_args()
root=Path(a.project).expanduser().resolve();m=bind(root)
c=m['dm55_catalog'].Catalog(read(root,WORK+'/observations.json'),read(root,WORK+'/supervision.json'),read(root,WORK+'/artifacts.json')['items'])
s=m['dm55_io'].Store(root,c.assets);supervisor=Supervisor(c,s,read(root,WORK+'/surface_plan.json'))
require(1<=a.views<=len(c.stream_ids),'Select between one and the available number of streams')
ids=[c.history(stream)[0] for stream in c.stream_ids[:a.views]]
image_inputs=c.inputs(s,ids) # Only this value belongs in an image model's input path.
training_targets=[supervisor.target(oid) for oid in ids] # Separate complete, privileged targets.
coverage=supervisor.coverage(ids) # Oracle diagnostic, NOT learned fusion.
print('Real RGB inputs:',len(image_inputs),'Complete pose targets:',len(training_targets))
print('Exposed material samples:',sum(bool(w) for w in coverage['sample_witnesses'].values()))
print('No selected exposure:',len(coverage['unsupported_sample_ids']))
print('Unchanged world target:',coverage['world_sample_id'])
print('No model, camera estimation or reconstruction executed.')
