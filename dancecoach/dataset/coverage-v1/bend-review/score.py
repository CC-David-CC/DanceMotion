"""Score timing marks after a reviewer returns a completed CSV. Visibility is a reviewer judgment."""
import argparse
import csv
import json
from pathlib import Path

from packet import COLUMNS, HERE


def score(file, key):
    with file.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=COLUMNS:
            raise ValueError("Expected the header from answers.csv")
        rows=list(reader)
    if len(rows)!=len(key) or {r["clip"] for r in rows}!=set(key):
        raise ValueError("Expected one response per clip")
    aliases={r["reviewer"].strip() for r in rows}
    if len(aliases)!=1 or not all(aliases):
        raise ValueError("Use one nonempty reviewer alias per file")
    results=[]
    for r in rows:
        truth=key[r["clip"]]
        choice=r["first"].strip().lower()
        if choice not in ("blue","orange","together","unclear"):
            raise ValueError(f"Invalid order in {r['clip']}")
        views=[r[v].strip().lower() for v in ("view_1","view_2")]
        if any(v not in ("both","blue","orange","neither") for v in views):
            raise ValueError(f"Invalid view judgment in {r['clip']}")
        result=dict(clip=r["clip"],reported_first=choice,reference_first=truth["first"],
                    order_correct=None if choice=="unclear" else choice==truth["first"],
                    view_judgments=views,notes=r["notes"])
        for who in ("blue","orange"):
            start,end=[r[f"{who}_{bound}_s"].strip() for bound in ("start","end")]
            if not (start or end):
                result[who]=None
                continue
            a,b=float(start),float(end)
            if not 0 <= a <= b <= truth["final_tick_s"]:
                raise ValueError(f"Invalid time interval for {who} in {r['clip']}")
            t=truth[who]
            result[who]=dict(interval_s=[a,b],reference_s=t,width_s=b-a,
                             contains_peak=a-1e-8<=t<=b+1e-8,midpoint_error_s=(a+b)/2-t)
        results.append(result)
    return dict(reviewer=aliases.pop(),cases=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers",type=Path)
    args=parser.parse_args()
    print(json.dumps(score(args.answers,json.loads((HERE/"evaluation-key.json").read_text())),indent=2))
