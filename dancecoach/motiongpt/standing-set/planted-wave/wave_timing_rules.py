"""Shared rules for comparing two observed wave intervals."""
import numpy as np

def trailing_median(track):
    filtered = track.copy()
    # Never smooth across an absent joint or fill a missing observation.
    for tick in range(2,len(track)):
        window = track[tick-2:tick+1]
        valid = np.isfinite(window).all(axis=(0,2))
        filtered[tick,valid] = np.median(window[:,valid],axis=0)
    assert np.array_equal(np.isfinite(filtered),np.isfinite(track))
    return filtered


def decision(raw, median):
    pairs = []
    for track in (raw,median):
        events = track['paired_crossings_s']
        if len(events)!=2 or [x for e in events for x in e]!=track['crossings_s']:
            return dict(status='withhold',reason='Two complete pairs with no extra crossing required.')
        pairs.append([[round(x*1000) for x in e] for e in events])
    a,b = pairs
    jitter = max(abs(x-y) for e,f in zip(a,b) for x,y in zip(e,f))
    if jitter>40:
        return dict(status='withhold',reason='Filter moves a crossing by more than two frames.',jitter_ms=jitter)
    durations = [[end-start for start,end in p] for p in pairs]
    differences = [second-first for first,second in durations]
    if differences[0]*differences[1]<=0:
        return dict(status='withhold',reason='Ordering unresolved across filters.',jitter_ms=jitter)
    return dict(status='compare',longer=2 if differences[0]>0 else 1,jitter_ms=jitter,
                raw_between_crossings_ms=durations[0],filtered_between_crossings_ms=durations[1])


