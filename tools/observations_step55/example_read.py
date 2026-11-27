#!/usr/bin/env python3
"""Read one existing selection through the image-only API; never run a model."""
from __future__ import annotations
import argparse
from pathlib import Path
from dm55_io import Store, strict, safe, require
from dm55_adapter import WORK
from dm55_verify import load_catalog

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--group-index',type=int,default=0);a=p.parse_args();root=Path(a.project).resolve()
    c=load_catalog(root);selections=strict(safe(root,WORK+'/selections.json').read_bytes())
    require(0 <= a.group_index < len(selections['groups']),'Group index out of range')
    group=selections['groups'][a.group_index];c.group_target(group)  # validates selection; no target in inputs
    inputs=c.inputs(Store(root,c.assets),group['observation_ids'])
    for x in inputs:
        print(x.observation_token, x.stream_token, 'timestamp_s='+repr(x.timestamp_s),
              'size='+str((x.width,x.height)), 'original_PNG_bytes='+str(len(x.png_bytes)))
    print('INPUTS_LOADED views='+str(len(inputs))+' calibration=False actor_truth=False learned_fusion=False')
if __name__=='__main__':main()
