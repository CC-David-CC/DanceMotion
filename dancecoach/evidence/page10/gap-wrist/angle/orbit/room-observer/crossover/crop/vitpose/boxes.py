from pathlib import Path
import json

here = Path(__file__).resolve().parent
rows = []
for r in json.loads((here.parent/"detections.json").read_text())["rows"]:
    records = r["native"]
    rows.append(dict(path=f"{r['take']}/{r['appearance']}/{r['view']}/frame-{r['tick']+1:04}.jpg",
                     sha256=r["sha256"],box=max(records,key=lambda d:d["person_score"])["box"] if records else None))
(here/"boxes.json").write_text(json.dumps(rows)+"\n")
