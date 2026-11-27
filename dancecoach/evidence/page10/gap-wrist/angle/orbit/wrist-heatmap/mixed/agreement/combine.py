"""Treat >4 px of between-model wrist disagreement in either view as an abstention."""
import argparse
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--first',type=Path,default=here.parent)
parser.add_argument('--second',type=Path,default=here.parents[1])
parser.add_argument('--out',type=Path,default=here)
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
for path in sorted(args.first.glob('pred-*.npz')):
    _,seed,shirt=path.stem.split('-')
    j=4 if seed=='470' or seed.startswith('left') else 5
    with np.load(path) as m,np.load(args.second/path.name) as c:
        xy=(m['xy']+c['xy'])*.5
        discrepancy=np.linalg.norm(m['xy'][:,:,j]-c['xy'][:,:,j],axis=-1).max(axis=0)
    np.savez_compressed(args.out/path.name,xy=xy,usable=discrepancy<=4,disagreement_px=discrepancy)
