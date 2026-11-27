from pathlib import Path
import hashlib,json
here=Path(__file__).resolve().parent
source=here.parents[3]/'detections.json'
rows=json.loads(source.read_text())['rows']
assert len(rows)==172
for method in ('detected','full'):
    records=[]
    for r in rows:
        people=[p for p in r['native'] if p['person_score']>=.8]
        box=people[0]['box'] if len(people)==1 else None
        records.append(dict(path=f"{r['take']}/{r['appearance']}/{r['view']}/frame-{r['tick']+1:04d}.jpg",
                            box=box if method=='detected' else [0,0,320,320],sha256=r['sha256']))
    folder=here/method
    folder.mkdir(exist_ok=True)
    (folder/'boxes.json').write_text(json.dumps(records,indent=1)+'\n')
(here/'detector-sha256.txt').write_text(hashlib.sha256(source.read_bytes()).hexdigest()+'\n')
