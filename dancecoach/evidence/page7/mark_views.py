"""Overlay the geometric witness on the retained synchronized views."""
from pathlib import Path
import hashlib
import json
from PIL import Image, ImageDraw

out = Path(__file__).resolve().parent
root = out.parents[2]
rows = json.loads((out/'right-leg-views.json').read_text())
sheet = Image.new('RGB', (1280, 4*394))
for i, row in enumerate(rows):
    source = 'occlusion_step60' if row['frame']==749 else 'occlusion_step61'
    views = json.loads((root/'data'/source/f"evidence_{row['frame']:06}.json").read_text())['views']
    for j, asset in enumerate(row['images']):
        if j == 1:
            views = json.loads((root/'data/occlusion_step59'/f"evidence_{row['frame']:06}.json").read_text())['views']
        view = next(v for v in views.values() if v['camera_id']==asset['camera'])
        sample = view['surface_samples'][row['surface']]
        assert sample['state']==row['moving_state' if j==0 else 'fixed_state']
        path = root/asset['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==asset['sha256']
        image = Image.open(path).convert('RGB').resize((640,360))
        x,y = [v/2 for v in sample['projection']['pixel_xy']]
        exposed = sample['state']=='exposed_sample'
        color = '#55ffc8' if exposed else '#ff9d45'
        draw = ImageDraw.Draw(image)
        draw.ellipse((x-7,y-7,x+7,y+7),outline='black',width=4)
        draw.ellipse((x-7,y-7,x+7,y+7),outline=color,width=2)
        sheet.paste(image,(640*j,394*i))
        caption = 'visible point' if exposed else 'blocked by dancer 001'
        ImageDraw.Draw(sheet).text((640*j+8,394*i+367),f"{row['time_s']:.2f} s   {asset['camera']}   {caption}",fill=color)
sheet.save(out/'marked-right-leg.jpg',quality=92)
