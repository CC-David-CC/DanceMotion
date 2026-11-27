"""Causal observation delivery around the unchanged Catalog.inputs reader.

One event = one ideal common-clock tick and its actually delivered observations.
There are no inferred frames, backfill, pose estimates, or truth in model packets.
"""
from __future__ import annotations
from dataclasses import dataclass, fields
from itertools import combinations
from typing import Iterable
from dm55_io import require, object_id
from dm55_catalog import Catalog, SensorInput, number

MAX_HISTORY = 8
SENSOR_FIELDS = {'observation_token','stream_token','timestamp_s','width','height','png_bytes'}

@dataclass(frozen=True)
class StreamHistory:
    stream_token: str
    observations: tuple[SensorInput, ...]
    newest_age_s: float

@dataclass(frozen=True)
class TemporalInput:
    timestamp_s: float
    new_observations: tuple[SensorInput, ...]
    histories: tuple[StreamHistory, ...]


class CausalHistory:
    """Retains the last K RECEIVED samples per seen stream, not the last K file frames.

    A gap does not clear history or refresh its time. Rejoining does not reset a
    stream and never retrieves withheld samples. State is committed only after
    validating a complete incoming event. This pure class sees no supervision.
    """
    def __init__(self, max_history: int = MAX_HISTORY):
        require(type(max_history) is int and 1 <= max_history <= 4096, 'Invalid history limit')
        self.max_history = max_history
        self._time = None
        self._history = {}
        self._seen = set()

    def advance(self, timestamp_s: float, received: Iterable[SensorInput]) -> TemporalInput:
        require(number(timestamp_s), 'Nonfinite/boolean delivery clock')
        require(self._time is None or timestamp_s > self._time, 'Delivery clock must strictly advance')
        rows = tuple(received)
        require(all(type(x) is SensorInput for x in rows), 'Only the shared SensorInput type is allowed')
        require(len({x.observation_token for x in rows}) == len(rows), 'Duplicate delivered observation')
        require(len({x.stream_token for x in rows}) == len(rows), 'Two current observations from one stream')
        for x in rows:
            require({f.name for f in fields(x)} == SENSOR_FIELDS, 'Unexpected input fields')
            require(isinstance(x.observation_token,str) and bool(x.observation_token)
                    and isinstance(x.stream_token,str) and bool(x.stream_token), 'Invalid routing token')
            require(number(x.timestamp_s) and x.timestamp_s == timestamp_s,
                    'Only exact synchronous current observations may be delivered')
            require(type(x.width) is int and x.width > 0 and type(x.height) is int and x.height > 0,
                    'Invalid image dimensions')
            require(isinstance(x.png_bytes,bytes) and bool(x.png_bytes), 'Missing immutable image payload')
            require(x.observation_token not in self._seen, 'A delivered observation cannot be delivered again')
            history = self._history.get(x.stream_token, ())
            require(not history or x.timestamp_s > history[-1].timestamp_s, 'Stream time must increase')
        # Canonical ordering of stream set, but strictly chronological order inside each stream.
        rows = tuple(sorted(rows,key=lambda x:x.stream_token))
        updated = dict(self._history)
        for x in rows:
            updated[x.stream_token] = (*updated.get(x.stream_token, ()), x)[-self.max_history:]
        result = TemporalInput(timestamp_s, rows, tuple(
            StreamHistory(s, updated[s], timestamp_s - updated[s][-1].timestamp_s) for s in sorted(updated)))
        self._time = timestamp_s
        self._history = updated
        self._seen.update(x.observation_token for x in rows)
        return result


class TemporalReader:
    """Infrastructure adapter: selects real inputs with the SAME Step55 reader.

    Group/session validation is sampler-side. The returned TemporalInput has no
    world targets, camera extrinsics, people IDs, file paths, or surface labels.
    One reader instance is one causal delivery history; create a new one to inspect
    a different schedule or replay from the beginning. Do not rewind a live reader.
    """
    def __init__(self, catalog: Catalog, store, max_history: int = MAX_HISTORY):
        self.catalog = catalog
        self.store = store
        self.buffer = CausalHistory(max_history)
        self._session = None

    def advance(self, timestamp_s: float, observation_ids: Iterable[str]) -> TemporalInput:
        require(not isinstance(observation_ids,(str,bytes)), 'Observation IDs must be a collection')
        ids = list(observation_ids)
        session = self._session
        if ids:
            group = self.catalog.group(ids)
            first = group['observation_ids'][0]
            incoming = self.catalog.supervision['bindings'][first]['appearance_session_id']
            require(session is None or incoming == session, 'A temporal history cannot cross source sessions')
            session = incoming
        records = self.catalog.inputs(self.store, ids)
        packet = self.buffer.advance(timestamp_s, records)
        self._session = session
        return packet


def packet_metadata(packet: TemporalInput) -> dict:
    """Reference-only diagnostic: no numeric pose labels or duplicate image bytes."""
    return {'timestamp_s':packet.timestamp_s,
            'new_observation_ids':[x.observation_token for x in packet.new_observations],
            'histories':[{'stream_token':h.stream_token,
                          'observation_ids':[x.observation_token for x in h.observations],
                          'newest_age_s':h.newest_age_s} for h in packet.histories]}


def fixed_events(catalog: Catalog, streams: Iterable[str]) -> list[dict]:
    streams = list(streams)
    require(streams and len(set(streams)) == len(streams) and set(streams) <= set(catalog.stream_ids),
            'Invalid fixed stream selection')
    times = sorted({r['timestamp_s'] for r in catalog.by_id.values()})
    return [{'timestamp_s':t, 'observation_ids':sorted(oid for oid,r in catalog.by_id.items()
             if r['timestamp_s'] == t and r['stream_id'] in streams)} for t in times]


def build_schedules(catalog: Catalog) -> dict:
    """Bounded fixture: all fixed nonempty subsets, plus 4 -> 2 -> 1 -> 0 -> 4.

    Names/order are opaque to the generic reader. Exhaustive subsets are a tiny
    regression fixture, not a proposed strategy for arbitrary camera counts.
    """
    streams = list(catalog.stream_ids)
    require(len(streams) == 4, 'This demonstration schedule is bound to four accepted streams')
    times = sorted({r['timestamp_s'] for r in catalog.by_id.values()})
    require(len(times) == 25, 'Expected the accepted 25-tick excerpt')
    scenarios = []
    for count in range(1,len(streams)+1):
        for subset in combinations(streams,count):
            scenarios.append({'id':object_id('delivery',list(subset)),
                              'label':f'Fixed {count} view'+('' if count==1 else 's'),
                              'kind':'fixed_subset', 'stream_ids':list(subset),
                              'events':fixed_events(catalog,subset)})
    events = []
    for i,t in enumerate(times):
        n = (4,2,1,0,4)[i//5]
        events.append({'timestamp_s':t,'observation_ids':sorted(oid for oid,r in catalog.by_id.items()
                       if r['timestamp_s'] == t and r['stream_id'] in streams[:n])})
    scenarios.append({'id':'availability_4_2_1_0_4', 'label':'4 → 2 → 1 → 0 → restored 4',
                      'kind':'withheld_observations', 'stream_ids':streams, 'events':events})
    return {'schema':'dancemotion.temporal_delivery_schedules.v1',
            'clock_profile':'ideal_common_clock_no_delivery_delay.v1',
            'history_limit_samples_per_stream':MAX_HISTORY,
            'semantics':'Declared observation withholding, not network loss simulation. No backfill on return.',
            'scenarios':scenarios}


def replay(catalog: Catalog, store, events: list[dict], max_history: int = MAX_HISTORY) -> list[dict]:
    reader = TemporalReader(catalog, store, max_history)
    result = []
    for event in events:
        require(set(event) == {'timestamp_s','observation_ids'}, 'Unexpected delivery event field')
        result.append(packet_metadata(reader.advance(event['timestamp_s'],event['observation_ids'])))
    return result


def validate_schedules(catalog: Catalog, schedules: dict) -> None:
    require(set(schedules) == {'schema','clock_profile','history_limit_samples_per_stream','semantics','scenarios'},
            'Malformed schedules')
    require(schedules == build_schedules(catalog), 'Stored delivery schedule changed')
