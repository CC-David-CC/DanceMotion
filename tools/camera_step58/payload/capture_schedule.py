"""Pure original-sample schedules shared by still and temporal capture.

A presentation clock never replaces the original recording clock. Only integer
sample selection is supported: no interpolation, nearest-frame rounding or speed
changes are performed by capture. Preview speed is independent display behavior.
"""
from __future__ import annotations
import copy
import math

SCHEMA = 'dancemotion.capture_schedule.v1'
REQUEST_SCHEMA = 'dancemotion.capture_schedule_request.v1'
WORK_REQUEST_SCHEMA = 'dancemotion.capture_work_request.v1'
MAX_SAMPLES = 100
CAMERAS = ('room_NE', 'room_NW', 'room_SW', 'room_SE')


def require(test, message):
    if not test:
        raise ValueError(message)


def validate_selection(frames):
    require(isinstance(frames, (tuple, list)) and 1 <= len(frames) <= MAX_SAMPLES,
            f'Capture requires 1..{MAX_SAMPLES} selected source samples')
    require(all(type(x) is int and x > 0 for x in frames), 'Source frames must be positive integers')
    require(list(frames) == sorted(set(frames)), 'Source frames must be unique and increasing')
    return tuple(frames)


def validate_request(value):
    """One ordered sample selection; presentation timing is optional work metadata.

    Historical schedule requests retain their four-view, uniform-presentation
    contract. A capture-work request may select a sparse batch and names its
    inventory explicitly; bind_inputs must match that inventory to actual cameras.
    A batch is not a video merely because all requested images were rendered.
    """
    keys = {'schema', 'source_manifest', 'source_sha256', 'source_fps',
            'source_frames', 'presentation_fps', 'camera_order'}
    require(isinstance(value, dict) and set(value) == keys, 'Unexpected capture schedule request fields')
    require(value['schema'] in (REQUEST_SCHEMA, WORK_REQUEST_SCHEMA), 'Unknown capture schedule request schema')
    frames = validate_selection(value['source_frames'])
    cameras = value['camera_order']
    require(isinstance(cameras, list) and bool(cameras) and
            all(isinstance(c, str) and c for c in cameras) and len(set(cameras)) == len(cameras),
            'Invalid requested camera inventory')
    rate = value['presentation_fps']
    if value['schema'] == REQUEST_SCHEMA:
        require(cameras == list(CAMERAS), 'Schedule must use all four fixed cameras in order')
        require(rate is not None, 'Historical sequence schedule requires a presentation rate')
    require(type(value['source_fps']) is int and value['source_fps'] > 0, 'Invalid source sample rate')
    if rate is not None:
        require(type(rate) is int and 0 < rate <= value['source_fps'], 'Invalid presentation rate')
        require(value['source_fps'] % rate == 0, 'Presentation rate must select exact integer source samples')
        stride = value['source_fps'] // rate
        require(len(frames) >= 2 and all(b-a == stride for a,b in zip(frames, frames[1:])),
                'Schedule spacing does not match the declared presentation rate')
    import re
    require(isinstance(value['source_sha256'], str) and re.fullmatch('[0-9a-f]{64}', value['source_sha256']),
            'Missing source digest')
    require(isinstance(value['source_manifest'], str) and bool(value['source_manifest']), 'Missing source path')
    return copy.deepcopy(value)


def build_schedule(selected, source_fps, presentation_fps=None, *, camera_order=None):
    require(type(source_fps) is int and source_fps > 0, 'Invalid original recording rate')
    require(camera_order is None or isinstance(camera_order,(tuple,list)), 'Camera order must be an explicit list')
    cameras = list(CAMERAS) if camera_order is None else list(camera_order)
    require(cameras and all(isinstance(x, str) and x for x in cameras) and len(cameras)==len(set(cameras)), 'Invalid camera inventory')
    frames = validate_selection([f['frame'] for f in selected])
    if presentation_fps is not None:
        require(type(presentation_fps) is int and 0 < presentation_fps <= source_fps
                and source_fps % presentation_fps == 0, 'Rate needs exact integer sample selection')
        stride = source_fps // presentation_fps
        require(len(frames) >= 2 and all(b-a == stride for a,b in zip(frames,frames[1:])),
                'Nonuniform or wrong-rate sequence')
    rows = []
    for index, f in enumerate(selected):
        t = f['time_seconds']
        require(type(t) in (int,float) and math.isfinite(t)
                and abs(t-(f['frame']-1)/source_fps) <= 1e-8, 'Original timestamp is off the sample clock')
        if rows:
            require(t > rows[-1]['source_time_seconds'], 'Original timestamps must increase')
        rows.append({'capture_index':index, 'source_frame':f['frame'],
                     'source_time_seconds':t,
                     'presentation_time_seconds':None if presentation_fps is None else index/presentation_fps})
    return {'schema':SCHEMA, 'source_fps':source_fps, 'presentation_fps':presentation_fps,
            'samples':rows, 'sample_count':len(rows), 'camera_order':cameras,
            'image_count':len(rows)*len(cameras),
            'recorded_sample_span_seconds':rows[-1]['source_time_seconds']-rows[0]['source_time_seconds'],
            'nominal_sample_span_seconds':(frames[-1]-frames[0])/source_fps,
            'presentation_duration_seconds':None if presentation_fps is None else len(rows)/presentation_fps,
            'presentation_rule':'Each selected still is held for one frame interval; no interpolated physical state.',
            'synchronization':'All cameras share the same original source sample at each capture index.',
            'render_order':'time_major_then_declared_camera_order', 'interpolation':'none',
            'complete_source_sequence':False}


def verify_schedule(actual, expected):
    """Require the exact schedule, including numeric types (True is not index 1)."""
    import json
    require(isinstance(actual, dict), 'Missing explicit capture schedule')
    require(json.dumps(actual, sort_keys=True, allow_nan=False) ==
            json.dumps(expected, sort_keys=True, allow_nan=False), 'Capture schedule or clock changed')
