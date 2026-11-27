"""Run the release detector on the packaged four-view RGB example."""
import argparse
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / "observer/view_count"))
from heatmap import infer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--device", default="cpu")
args = parser.parse_args()
infer(here / "sample-rgb.npz", here / "heatmap.pt", args.output, args.device)
pixel_error = np.abs(np.load(args.output) - np.load(here / ("sample-expected-cpu.npy" if args.device == "cpu" else "sample-four-frame-gpu.npy"))).max()
assert pixel_error < .01, pixel_error
print("Four-view sample reproduced; maximum difference in native pixels:", pixel_error)
