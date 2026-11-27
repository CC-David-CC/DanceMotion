"""Track seeded image templates within a fixed +/-32 pixel search window."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path('/inputs')
tracks = {}
for camera, starts in json.loads((root/'seeds.json').read_text()).items():
    locations = np.rint(starts).astype(int)
    first = np.array(Image.open(root/f'{camera}-0.png').convert('L'), dtype=np.float32)
    templates = [first[y-8:y+9,x-8:x+9] for x,y in locations]
    velocity = np.zeros_like(locations, dtype=float)
    frames = []
    for i in range(1,len(list(root.glob(f'{camera}-*.png')))):
        image = np.array(Image.open(root/f'{camera}-{i}.png').convert('L'), dtype=np.float32)
        points = []
        for track, (patch,(x,y)) in enumerate(zip(templates,locations)):
            search = image[y-40:y+41,x-40:x+41]
            windows = np.lib.stride_tricks.sliding_window_view(search,patch.shape)
            errors = np.square(windows-patch).mean(axis=(-1,-2))
            if '--motion-prior' in sys.argv:
                # Penalize deviations from the predicted translation in squared grayscale units.
                dy_grid, dx_grid = np.mgrid[-32:33,-32:33]
                vx,vy = velocity[track]
                errors += (dx_grid-vx)**2 + (dy_grid-vy)**2
            dy,dx = np.unravel_index(np.argmin(errors),errors.shape)
            points.append([int(x+dx-32),int(y+dy-32)])
        velocity = .5 * velocity + .5 * (np.asarray(points) - locations)
        locations = points
        frames.append(points)
    tracks[camera] = frames
print(json.dumps(tracks))
