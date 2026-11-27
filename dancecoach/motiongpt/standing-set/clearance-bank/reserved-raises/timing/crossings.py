"""Bracket transitions between sustained below- and above-shoulder observations."""
from itertools import groupby
from pathlib import Path
import json
import numpy as np

here = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

def crossing_events(rows):
    # Require two consecutive capture ticks on each side outside the existing
    # 0.1 arm-length abstention band. A repeated evidence tick adds no support.
    previous_tick = None
    previous_sign = 0
    stable_sign = 0
    last_stable_tick = None
    events = []
    for row in rows:
        tick = row["evidence_tick"]
        if previous_tick == tick:
            continue
        value = row["estimate"]
        sign = 0 if value is None or abs(value)<0.1 else int(np.sign(value))
        if sign and previous_tick is not None and tick==previous_tick+1 and sign==previous_sign:
            if stable_sign and stable_sign!=sign:
                events.append(dict(direction="up" if sign>0 else "down",
                                   start_tick=last_stable_tick,end_tick=tick-1,
                                   available_tick=row["now"]))
            stable_sign = sign
            last_stable_tick = tick
        previous_tick = tick
        previous_sign = sign
    return events


if __name__ == '__main__':
    predictions=[]
    for window in ("timing","descent"):
        rows=read(here.parent/window/"frozen.json")
        def key(r):
            return (r["clip"],r["side"],r["delay_ticks"],r["policy"])
        for (clip,side,lag,policy),group in groupby(sorted(rows,key=key),key=key):
            group=list(group)
            predictions.append(dict(window=window,clip=clip,side=side,lag=lag,policy=policy,
                                    start_tick=group[0]["evidence_tick"],end_tick=group[-1]["evidence_tick"],
                                    events=crossing_events(group)))
    (here/"crossings-frozen.json").write_text(json.dumps(predictions,indent=2))

    results=[]
    for row in predictions:
        with np.load(here.parent/row["clip"]/"standing-controller-50hz-d450-world-arms2x/motion.npz") as f:
            xyz=f["positions_y_up"]
            times=f["time_s"]
        side=int(row["side"]=="right")
        above=xyz[:,20+side,1]>xyz[:,16+side,1]
        changes=[(i,"up" if above[i] else "down") for i in range(row["start_tick"]+1,row["end_tick"]+1)
                 if above[i]!=above[i-1]]
        matched=set()
        events=[]
        for event in row["events"]:
            hits=[i for i,d in changes if i not in matched and d==event["direction"] and event["start_tick"]<i<=event["end_tick"]]
            if hits:
                matched.add(hits[0])
            events.append(dict(**event, matched_tick=hits[0] if hits else None,
                               interval_s=[times[event["start_tick"]],times[event["end_tick"]]],
                               available_s=times[event["available_tick"]]))
        results.append(dict(row,events=events,reference=[dict(tick=i,time_s=times[i],direction=d) for i,d in changes],
                            unmatched_reference_ticks=[i for i,d in changes if i not in matched]))
    (here/"crossings-scored.json").write_text(json.dumps(results,indent=2))
