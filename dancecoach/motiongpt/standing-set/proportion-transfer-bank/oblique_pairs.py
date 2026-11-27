"""Evaluate a pair of oblique cameras on three previously rendered performances."""
import argparse
import json
import numpy as np
from associate_arm import bank, digest, evaluate, predict, read

reserved = bank.parent/"clearance-bank/reserved-raises"
pairs = [(bank/"camera-test",bank/"camera-test-rotated"), (reserved/"original-rig",reserved)]
path = bank/"oblique-pair-predictions.json"
parser = argparse.ArgumentParser()
parser.add_argument("stage",choices=["predict","evaluate"])
args = parser.parse_args()
if args.stage == "predict":
    frozen = {str(a.relative_to(bank.parent)):predict(a,b) for a,b in pairs}
    path.write_text(json.dumps(frozen,indent=2)+"\n")
else:
    frozen = read(path)
    for a,b in pairs:
        record = frozen[str(a.relative_to(bank.parent))]
        for clip in {r["clip"] for r in record["rows"]}:
            with np.load(a/clip/"capture/mesh.npz") as first, np.load(b/clip/"capture/mesh.npz") as second:
                np.testing.assert_array_equal(first["xyz"],second["xyz"])
    results = evaluate(frozen)
    (bank/"oblique-pair-results.json").write_text(json.dumps(dict(predictions_sha256=digest(path),layouts=results),indent=2)+"\n")
    print(results)
