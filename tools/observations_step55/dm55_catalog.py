"""Camera-count-independent selection and explicit input/supervision boundary.

No Blender, physics, learning, projection or intersection code belongs here.
A synchronous set is a sampler contract, NOT a learned cross-camera association.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Any, Iterable
from dm55_io import ContractError, require, object_id, Store, check_png_header

PROFILE = {
    'name': 'rgb_with_ideal_synchronized_timestamps.v1',
    'clock': 'ideal_common_seconds',
    'timestamp_origin': 'exact_retained_simulation_clock',
    'calibration_in_model_inputs': False,
    'routing_identifiers_are_not_model_features': True,
    'exposure_duration_and_delivery_time_available': False,
}
OBS_FIELDS = {'id', 'stream_id', 'timestamp_s', 'width', 'height', 'image_asset_id'}


def number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class SensorInput:
    """Image bytes and declared sensor metadata only; routing tokens are opaque.

This API boundary is not filesystem isolation. Do not feed routing tokens into
learned embeddings. Exact camera pose and actor labels require supervised().
"""
    observation_token: str
    stream_token: str
    timestamp_s: float
    width: int
    height: int
    png_bytes: bytes


class Catalog:
    def __init__(self, observations: dict, supervision: dict, assets: dict):
        # Own our metadata: a caller cannot mutate a previously validated catalog.
        self.observations = copy.deepcopy(observations)
        self.supervision = copy.deepcopy(supervision)
        self.assets = copy.deepcopy(assets)
        self.validate()

    def validate(self) -> None:
        o, t = self.observations, self.supervision
        require(set(o) == {'schema', 'input_profile', 'items'}, 'Unexpected observation fields (possible truth leak)')
        require(o['schema'] == 'dancemotion.sensor_observations.v1' and o['input_profile'] == PROFILE,
                'Unsupported sensor input profile')
        require(t.get('schema') == 'dancemotion.observation_supervision.v1', 'Unsupported supervision schema')
        require(isinstance(o['items'], list) and bool(o['items']), 'Empty observation catalog')
        self.by_id = {}
        stream_clocks = set()
        stream_sessions = {}
        for row in o['items']:
            require(isinstance(row, dict) and set(row) == OBS_FIELDS, 'Unexpected observation field (possible truth leak)')
            oid, sid = row['id'], row['stream_id']
            require(isinstance(oid, str) and oid.startswith('obs_') and oid not in self.by_id, 'Duplicate/invalid observation ID')
            require(isinstance(sid, str) and sid.startswith('stream_'), 'Invalid stream ID')
            require(number(row['timestamp_s']), 'Invalid sensor timestamp')
            for k in ('width', 'height'):
                require(type(row[k]) is int and row[k] > 0, 'Invalid image dimension')
            aid = row['image_asset_id']
            require(aid in self.assets and self.assets[aid]['kind'] == 'rgb_image', 'Observation must reference RGB asset')
            require((sid, row['timestamp_s']) not in stream_clocks, 'Duplicate stream/time observation')
            stream_clocks.add((sid, row['timestamp_s']))
            require(oid in t['bindings'], 'Missing supervision binding')
            b = t['bindings'][oid]
            require(set(b) == {'view_id', 'appearance_session_id'}, 'Malformed observation supervision binding')
            require(b['view_id'] in t['views'] and b['appearance_session_id'] in t['sessions'], 'Dangling supervision binding')
            v = t['views'][b['view_id']]
            require(v['world_sample_id'] in t['world_samples'], 'Missing authoritative world sample')
            w = t['world_samples'][v['world_sample_id']]
            require(w['episode_id'] in t['episodes'], 'Unknown world episode')
            session = t['sessions'][b['appearance_session_id']]
            require(session['episode_id'] == w['episode_id'], 'Session and world episode disagree')
            require(row['timestamp_s'] == w['timestamp_s'], 'Observation/world timestamp mismatch')
            key = (b['appearance_session_id'], v['source_camera_id'])
            if sid in stream_sessions: require(stream_sessions[sid] == key, 'Stream changes identity/session')
            else: stream_sessions[sid] = key
            self.by_id[oid] = row
        require(set(t['bindings']) == set(self.by_id), 'Extra/missing observation bindings')
        require(len(set(stream_sessions.values())) == len(stream_sessions), 'Duplicate stream handles for same sensor session')
        require({b['view_id'] for b in t['bindings'].values()} == set(t['views']), 'Unused/missing view truth')
        require({v['world_sample_id'] for v in t['views'].values()} == set(t['world_samples']), 'Unused/missing world truth')
        for v in t['views'].values():
            require(isinstance(v['source_camera_id'], str) and bool(v['source_camera_id']), 'Invalid sensor source identity')
            require(v['surface_query_indices'] == sorted(set(v['surface_query_indices'])), 'Duplicate/unordered query references')
            require(all(type(i) is int and i >= 0 for i in v['surface_query_indices']), 'Invalid query index')
        self.stream_ids = tuple(sorted(stream_sessions))

    def group(self, observation_ids: Iterable[str]) -> dict:
        """Select one or more co-observations. No padding or implicit deduplication.

This is the deliberately bounded synchronized, single-appearance curriculum.
Cross-time/asynchronous and disconnected-scene grouping need their own contracts.
        """
        ids = list(observation_ids)
        require(bool(ids), 'A synchronous group needs at least one actual observation')
        require(all(isinstance(x, str) for x in ids) and len(set(ids)) == len(ids), 'Duplicate/invalid requested observation')
        require(all(x in self.by_id for x in ids), 'Unknown requested observation')
        require(len({self.by_id[x]['stream_id'] for x in ids}) == len(ids), 'Two observations from the same stream')
        bindings = [self.supervision['bindings'][x] for x in ids]
        require(len({b['appearance_session_id'] for b in bindings}) == 1, 'Alternate lighting sessions are not extra cameras')
        worlds = {self.supervision['views'][b['view_id']]['world_sample_id'] for b in bindings}
        require(len(worlds) == 1, 'Different world samples/scenes cannot form a synchronous set')
        ids.sort()
        return {'id': object_id('group', ids), 'observation_ids': ids}

    def group_target(self, group: dict) -> dict:
        """Supervisor-only handle: unchanged by selecting fewer cameras."""
        valid = self.group(group['observation_ids'])
        require(group == valid, 'Malformed/reidentified group')
        b = self.supervision['bindings'][valid['observation_ids'][0]]
        v = self.supervision['views'][b['view_id']]
        return copy.deepcopy(self.supervision['world_samples'][v['world_sample_id']])

    def inputs(self, store: Store, observation_ids: Iterable[str]) -> tuple[SensorInput, ...]:
        """Materialize a group or history in its supplied order, with no truth fields."""
        ids = list(observation_ids)
        require(len(ids) == len(set(ids)) and all(x in self.by_id for x in ids), 'Invalid input selection')
        result = []
        for oid in ids:
            row = self.by_id[oid]
            raw = store.read(row['image_asset_id'])
            check_png_header(raw,row['width'],row['height'])
            result.append(SensorInput(oid, row['stream_id'], row['timestamp_s'], row['width'], row['height'], raw))
        return tuple(result)  # Empty selection means no observation, never a synthetic frame.

    def history(self, stream_id: str) -> list[str]:
        require(stream_id in self.stream_ids, 'Unknown stream')
        return [x['id'] for x in sorted(self.by_id.values(), key=lambda r: r['timestamp_s']) if x['stream_id'] == stream_id]

    def supervised(self, observation_id: str) -> dict:
        require(observation_id in self.by_id, 'Unknown observation')
        b = self.supervision['bindings'][observation_id]
        v = self.supervision['views'][b['view_id']]
        w = self.supervision['world_samples'][v['world_sample_id']]
        return copy.deepcopy({'binding': b, 'view': v, 'world_sample': w,
                              'episode': self.supervision['episodes'][w['episode_id']]})

    def all_groups(self, *, budget: int = 10000) -> list[dict]:
        """Exhaustive only for this small fixture; fail before exponential expansion."""
        require(type(budget) is int and budget > 0, 'Invalid enumeration budget')
        buckets = {}
        for oid, b in self.supervision['bindings'].items():
            v = self.supervision['views'][b['view_id']]
            buckets.setdefault((b['appearance_session_id'], v['world_sample_id']), []).append(oid)
        total = sum((1 << len(v)) - 1 for v in buckets.values())
        require(total <= budget, 'Subset enumeration exceeds declared budget; explicitly select views instead')
        result = []
        for key in sorted(buckets):
            values = sorted(buckets[key])
            for count in range(1, len(values)+1):
                result.extend(self.group(c) for c in combinations(values, count))
        return result


def validate_splits(catalog: Catalog, assignments: dict[str, str]) -> None:
    """Reject assigning overlapping physical lineages to different dataset splits.

No split is invented. All supplied observations must have an explicit assignment.
The source experiment is also a lineage token: mirrored/near-related trials from
one experiment are conservatively kept together, not only identical gzip bytes.
    """
    require(set(assignments) == set(catalog.by_id), 'Incomplete/extra split assignments')
    seen = {}
    for oid, split in assignments.items():
        require(isinstance(split, str) and bool(split), 'Invalid split assignment')
        episode = catalog.supervised(oid)['episode']
        for lineage in episode['lineage_tokens']:
            require(lineage not in seen or seen[lineage] == split, 'Related source lineage crosses dataset splits')
            seen[lineage] = split
