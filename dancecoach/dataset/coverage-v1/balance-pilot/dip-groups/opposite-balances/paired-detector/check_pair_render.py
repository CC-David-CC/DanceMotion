import json
from pathlib import Path
import sys
import bpy

root=Path(sys.argv[-1]).resolve()
design=json.loads((root/'paired-detector-design.json').read_text())
scene=bpy.context.scene
for index in (1,2):
    scene.objects[f'dancer_{index:03}'].hide_render=False
for stream,view in design['streams'].items():
    scene.camera=scene.objects[view]
    destination=root/'solo-control-replay'/stream
    destination.mkdir(parents=True,exist_ok=True)
    for tick in design['ticks']:
        scene.frame_set(tick+1)
        scene.render.filepath=str(destination/f'{tick:04d}.png')
        bpy.ops.render.render(write_still=True)
