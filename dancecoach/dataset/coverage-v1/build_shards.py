"""Build a manifest of performance-disjoint, balanced rig and camera captures."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
repo=here.parents[2]
bank=repo/"dancecoach/motiongpt/standing-set/phrase-bank-261126"


def manifest():
    protocol=json.loads((here/"protocol.json").read_text())
    historical=json.loads((here.parent/"planted-capture/dataset.json").read_text())["rows"]
    known={r["group"]:r["split"] for r in historical}
    assigned={}
    rows=[]
    for s,config in enumerate(protocol["strata"]):
        skill=config["skill"]
        passed=[r for r in json.loads((bank/skill/"qualification.json").read_text()) if r["accepted"]]
        previous=[config["training_seed"],config["development_seed"]]
        fresh=sorted((r for r in passed if r["seed"] not in previous and r["group"] not in known),key=lambda r:r["seed"])
        if not fresh:raise ValueError(f"No qualifying reserved {skill} source")
        for split,seed in zip(("train","development","test"),previous+[fresh[0]["seed"]],strict=True):
            row=next(r for r in passed if r["seed"]==seed)
            if row["group"] in assigned: raise ValueError("Duplicate performance")
            if split=="train" and known.get(row["group"])=="held_out": raise ValueError("Source crossed earlier split")
            assigned[row["group"]]=split
            # Different source splits have disjoint rigs paths. Reusing each path
            # across builds gives a controlled comparison of body proportions.
            path_seed={"train":37200,"development":48200,"test":59300}[split]+s
            for build in config["builds"]:
                trial=row["trials"][build]
                if not trial["passed"]: raise ValueError("Unqualified body variant")
                rows.append(dict(shard=f"{skill}-{seed}-{build}",split=split,skill=skill,seed=seed,
                                 prompt=row["prompt"],build=build,group=row["group"],path_seed=path_seed,
                                 trial=str(Path(trial["trial"]).relative_to(repo)),frames=trial["frames"]))
    return rows


if __name__=="__main__":
    path=here/"shards.json"
    result=manifest()
    if path.exists() and json.loads(path.read_text())!=result:raise ValueError("Existing split differs")
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(len(result),"shards",sum(r["frames"]*8 for r in result),"planned images")
