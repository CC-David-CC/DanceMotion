#!/usr/bin/env python3
"""Inspect actual image-only histories; no learned model or tensors are created."""
import argparse
from pathlib import Path
from dm56_shared import bind,WORK

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--tick',type=int,default=17);p.add_argument('--scenario',default='availability_4_2_1_0_4')
    args=p.parse_args();root=Path(args.project).expanduser().resolve();bind(root)
    from dm55_io import strict,safe,Store,require
    from dm56_adapter import load_output
    from dm56_temporal import TemporalReader
    c=load_output(root);store=Store(root,c.assets)
    schedules=strict(safe(root,WORK+'/delivery_schedules.json').read_bytes())
    choices={s['id']:s for s in schedules['scenarios']}
    require(args.scenario in choices,'Unknown schedule');s=choices[args.scenario]
    require(0<=args.tick<len(s['events']),'Invalid tick')
    reader=TemporalReader(c,store,schedules['history_limit_samples_per_stream'])
    for event in s['events'][:args.tick+1]:packet=reader.advance(event['timestamp_s'],event['observation_ids'])
    print('Timestamp:',repr(packet.timestamp_s),'| Current observations:',len(packet.new_observations))
    for h in packet.histories:
        print(h.stream_token,'received=',len(h.observations),'newest_age_s=',repr(h.newest_age_s),
              'timestamps=',[x.timestamp_s for x in h.observations])
    print('Original PNG bytes were read through Catalog.inputs. No supervisor labels entered the temporal packet.')
if __name__=='__main__':main()
