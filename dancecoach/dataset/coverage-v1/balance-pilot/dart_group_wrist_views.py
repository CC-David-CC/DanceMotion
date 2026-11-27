"""Count and localize cross-person wrist occlusion in the paired wave and overhead raise."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2], strict=True))


def main(folder):
    sources = json.loads((folder / "sources.json").read_text())
    parts = {"right-wave":"right_wrist","raise-left":"left_wrist"}
    measures = []
    with np.load(folder / "training.npz") as pack:
        cams, rooms = pack["cameras"].tolist(), pack["rooms"].tolist()
        cl, owner = pack["first_surface_class"], pack["first_surface_owner"]
        times = pack["time_s"]
        names = pack["joint_names"].tolist()
        world = pack["world_m"]
        for ri,room in enumerate(rooms):
            for dancer,source in enumerate(sources):
                wrist = parts[source["skill"]]
                joint = names.index(wrist)
                level = "right_elbow" if source["skill"]=="right-wave" else "left_shoulder"
                active = world[ri,:,dancer,joint,2] > world[ri,:,dancer,names.index(level),2]
                labels = cl[ri,:,:,dancer,joint]
                crossed = labels == 3
                np.testing.assert_array_equal(owner[ri,:,:,dancer,joint][crossed], np.full(crossed.sum(),2-dancer))
                ray = (labels == 1) | (labels == 2)
                for a,b in permutations(range(len(cams)),2):
                    mask = crossed[:,a] & ray[:,b]
                    spans = runs(mask)
                    if not spans:
                        continue
                    start, end = max(spans,key=lambda s:s[1]-s[0])
                    active_runs = runs(active & mask)
                    longest = max(active_runs,key=lambda s:s[1]-s[0]) if active_runs else None
                    measures.append(dict(room=room, dancer=pack["subjects"][dancer].item(), action=source["skill"], joint=wrist,
                                         blocked_view=cams[a], other_view=cams[b], paired_ticks=int(mask.sum()),
                                         longest_ticks=int(end-start), first_tick=int(start), last_tick=int(end-1),
                                         first_s=float(times[start]), last_s=float(times[end-1]),
                                         active_definition=f"{wrist} above {level}",active_paired_ticks=int((active & mask).sum()),
                                         longest_active_ticks=int(longest[1]-longest[0]) if longest else 0,
                                         active_span_s=[float(times[longest[0]]),float(times[longest[1]-1])] if longest else None))
        totals = {}
        for ri,room in enumerate(rooms):
            crossed = cl[ri] == 3
            ray = (cl[ri] == 1) | (cl[ri] == 2)
            affected = crossed.any(axis=1)
            alternate = ray.any(axis=1)
            totals[room] = dict(cross_person_rays=int(crossed.sum()), affected_dancer_joint_times=int(affected.sum()),
                                with_other_view=int((affected & alternate).sum()), without_other_view=int((affected & ~alternate).sum()))
    measures.sort(key=lambda r:(-r["longest_active_ticks"],-r["longest_ticks"],-r["paired_ticks"],r["room"],r["dancer"]))
    result = dict(coverage="One ray hits the other dancer first, while a different ray reaches the target or hits the intended dancer first. Self-occlusion can remain.",
                  totals=totals, pairs=measures)
    (folder/"wrist-views.json").write_text(json.dumps(result,indent=2)+"\n")
    print(totals,measures[:1])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",type=Path)
    main(parser.parse_args().scene.resolve())
