"""Join camera observations only when both archives describe the same physical timeline."""
import argparse
from pathlib import Path
import numpy as np


def merge(original, added, output):
    with np.load(original) as a, np.load(added) as b:
        fields = {k:a[k] for k in ("group","time_s","rooms","xyz")}
        for key, value in fields.items():
            np.testing.assert_array_equal(value,b[key],err_msg=key)
        cameras = np.concatenate([a["cameras"],b["cameras"]])
        if len(set(cameras)) != len(cameras):
            raise ValueError("Duplicate camera identity in training archives")
        fields["cameras"] = cameras
        for key in ("rgb","K","cv"):
            fields[key] = np.concatenate([a[key],b[key]],axis=2)
        np.savez_compressed(output,**fields)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("original","added","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    merge(args.original,args.added,args.output)
