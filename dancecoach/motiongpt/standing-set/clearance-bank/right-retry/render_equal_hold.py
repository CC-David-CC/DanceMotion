"""Show the original and retry windows selected from the equal-rate right-wrist estimates."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

dest=Path(__file__).resolve().parent/'equal-rate'
right=json.loads((dest/'results.json').read_text())['results']['right']
sheet=Image.new('RGB',(864,492),'#182634')
font=ImageFont.truetype('DejaVuSans.ttf',17)
for row,take in enumerate(('original','retry')):
    window=right['takes'][take]['learned']
    folder=dest/take/'capture'
    shots=json.loads((folder/'scene.json').read_text())['shots']
    selected=[s for s in shots if s['view']=='front' and window['start_s']<=round(s['time_s'],2)<=window['end_s']]
    assert len(selected)==3
    for i,s in enumerate(selected):
        with Image.open(folder/'front'/f"{s['tick']:04d}.png") as im:
            sheet.paste(im.resize((288,216),Image.Resampling.LANCZOS),(i*288,row*246+30))
        ImageDraw.Draw(sheet).text((i*288+6,row*246+4),f"{take.capitalize()} · {s['time_s']:.2f} s",font=font)
sheet.save(dest/'hold-windows.jpg',quality=91)
