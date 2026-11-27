"""Read original PNGs through unchanged sensor/temporal interfaces, not the UI."""
import argparse,json
from pathlib import Path
from dm58_common import *
from dm58_index import load_catalog
p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--moving-only',action='store_true');args=p.parse_args()
root=Path(args.project).expanduser().resolve();checkpoint(root);modules=bind(root);c=load_catalog(root,WORK,modules)
io=modules['dm55_io'];t=modules['dm56_temporal'];streams=list(c.stream_ids)
if args.moving_only:
    streams=[sid for sid in streams if c.supervised(c.history(sid)[0])['view']['source_camera_id']==CAMERA]
r=t.TemporalReader(c,io.Store(root,c.assets))
for event in t.fixed_events(c,streams):
    packet=r.advance(event['timestamp_s'],event['observation_ids'])
    print(json.dumps(t.packet_metadata(packet),sort_keys=True))
