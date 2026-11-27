"""White, downward-facing ceiling area lights: one canonical explicit structure.

Presets only construct data. The renderer never dispatches on a preset name.
No camera, geometry, motion or learned-observer settings belong in this module.
The existing neutral source specification remains byte-for-value identical.
"""
from __future__ import annotations
import math

PRESETS = ('neutral', 'single_soft', 'single_small')
CEILING_POSITIONS = ((-4., -2.5, 3.8), (-4., 2.5, 3.8),
                     (4., -2.5, 3.8), (4., 2.5, 3.8))
_KEYS = {'profile', 'engine', 'world_strength', 'area_power_w', 'area_size_m', 'positions_m'}


def validate_lighting(spec: dict) -> dict:
    if not isinstance(spec, dict) or set(spec) != _KEYS:
        raise ValueError('Lighting must contain exactly the declared ceiling-light fields')
    if spec['profile'] != 'neutral_area_lights.v1' or spec['engine'] != 'BLENDER_EEVEE':
        raise ValueError('Unsupported lighting profile or rendering engine')
    # Bounds describe this construction fixture, not a claim to cover all lighting.
    for name, lo, hi in (('world_strength', 0., 1.), ('area_power_w', 0., 10000.),
                         ('area_size_m', 0.05, 4.)):
        value = spec[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not lo <= value <= hi):
            raise ValueError(f'{name} must be a finite number in [{lo}, {hi}]')
    positions = spec['positions_m']
    if not isinstance(positions, list) or not 1 <= len(positions) <= 4:
        raise ValueError('Select one through four ceiling fixtures')
    seen = set()
    for point in positions:
        if (not isinstance(point, list) or len(point) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in point)):
            raise ValueError('Each ceiling-light position must be a finite 3-vector')
        key = tuple(point)
        if key not in CEILING_POSITIONS or key in seen:
            raise ValueError('Ceiling positions must be distinct members of the existing fixture')
        seen.add(key)
    return spec


def lighting_spec(name: str = 'neutral') -> dict:
    if name not in PRESETS:
        raise ValueError(f'Unknown lighting preset: {name!r}')
    value = {'profile': 'neutral_area_lights.v1', 'engine': 'BLENDER_EEVEE',
             'world_strength': 0.08 if name == 'neutral' else 0.,
             'area_power_w': 1000.,
             'area_size_m': 0.25 if name == 'single_small' else 4.,
             'positions_m': [list(p) for p in (CEILING_POSITIONS if name == 'neutral'
                                              else CEILING_POSITIONS[-1:])]}
    return validate_lighting(value)
