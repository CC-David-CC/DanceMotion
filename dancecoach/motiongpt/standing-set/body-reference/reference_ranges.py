"""Run with pandas and paths to NHANES 2021–23 BMX_L and DEMO_L XPT files."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

body, demo = [pd.read_sas(path,format="xport") for path in sys.argv[1:]]
people = body.merge(demo,on="SEQN",validate="one_to_one")
rows = []
for low, high in [(5,7),(8,12),(13,17),(18,39),(40,64),(65,79),(80,80)]:
    group = people[people.RIDAGEYR.between(low, high) & (people.WTMEC2YR>0)]
    metrics = {}
    for field,flag in [("BMXHT","BMIHT"),("BMXARML","BMIARML"),("BMXLEG","BMILEG"),
                       ("BMXARMC","BMIARMC"),("BMXWAIST","BMIWAIST")]:
        valid = group.dropna(subset=[field,"BMXHT"])
        valid = valid[valid[flag].isna() & valid.BMIHT.isna()]
        if valid.empty:
            continue
        x = valid[field] if field == "BMXHT" else 100*valid[field]/valid.BMXHT
        order = np.argsort(x.to_numpy())
        w = valid.WTMEC2YR.to_numpy()[order]
        q = np.interp([.05,.95],(np.cumsum(w)-.5*w)/w.sum(),x.to_numpy()[order])
        metrics[field] = dict(n=len(valid),p05_p95=np.round(q,1).tolist())
    rows.append(dict(age="80+" if low==80 else f"{low}-{high}",metrics=metrics))
    print(rows[-1]["age"],[m["p05_p95"] for m in metrics.values()])
Path(__file__).with_name("ranges.json").write_text(json.dumps(rows,indent=2)+"\n")
