"""Render the sole-fitted mesh at the exact capture times of the delayed-camera demonstration."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
bank=here.parents[2]/'motiongpt/standing-set/proportion-transfer-bank'
rotated=bank/'camera-test-rotated/left-raise/capture'
fitted=bank/'corrected-feet/capture'
job=here/'sole-fitted'
out=job/'capture'
out.mkdir(parents=True,exist_ok=True)
dest=here.parents[2]/'site/6/wrist-hold/equal/delay'
def link(src,dst):
    if not dst.exists():dst.symlink_to(os.path.relpath(src.resolve(),dst.parent))
scene=json.loads((rotated/'scene.json').read_text())
other=json.loads((fitted/'scene.json').read_text())
assert scene['source']==other['source']
assert [s for s in scene['shots'] if s['view']=='orbit']==[s for s in other['shots'] if s['view']=='orbit']
with np.load(rotated/'mesh.npz') as old,np.load(fitted/'mesh.npz') as new:
    np.testing.assert_array_equal(old['xyz'],new['xyz'])
link(fitted/'mesh.npz',out/'mesh.npz')
link(bank/'corrected-feet/render_blender.py',job/'render_blender.py')
for view in ('front','orbit'):link(rotated/(view+'-targets.npy'),out/(view+'-targets.npy'))
scene['shots']=[s for s in scene['shots'] if s['view']=='front']
(out/'scene.json').write_text(json.dumps(scene))
with (out/'blender.log').open('w') as log:
    subprocess.run(['blender','-b','-t','8','--python-exit-code','1','-P',bank.parents[1]/'ensemble-pilot/skinned-crossing/render.py',
                    '--',out],stdout=log,stderr=subprocess.STDOUT,check=True)
for f in json.loads((dest/'frames.json').read_text()):
    for view,source in [('front',out),('orbit',fitted)]:
        if view=='orbit' and f['dropped']:continue
        with Image.open(source/view/f"{f['tick']:04}.png") as image:
            image.thumbnail((384,288))
            image.save(dest/f"fitted-{view}-{f['tick']}.webp",quality=84)
from PIL import ImageDraw
tick=27
feet=np.load(rotated/'orbit-targets.npy')[tick,0,[7,8,10,11]]
x,y=feet.mean(axis=0).astype(int)
box=(x-55,y-35,x+55,y+32)
plate=Image.new('RGB',(660,242),'#17232a')
draw=ImageDraw.Draw(plate)
for col,(root,label) in enumerate([(rotated,'Original wrist-model input'),(fitted,'Fitted foot rendering')]):
    with Image.open(root/'orbit'/f'{tick:04}.png') as im:
        plate.paste(im.crop(box).resize((330,201)),(330*col,41))
    draw.text((12+330*col,10),label,fill='white',font_size=20)
plate.save(dest/'compare-feet.webp',quality=94)
