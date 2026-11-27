"""Show the learned and reference interval boundaries on the rendered camera images."""
import json
from pathlib import Path
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
source=here.parents[2]/'motiongpt/standing-set/clearance-bank/right-retry/equal-rate'
result=json.loads((here/'corrected-duration-results.json').read_text())['results']
canvas=Image.new('RGB',(960,840),'white')
draw=ImageDraw.Draw(canvas)
for i,row in enumerate(r for r in result if r['method']=='single' and r['side']=='right'):
    take,view=row['take'],row['view']
    top=i*210
    draw.text((8,top+4),f'{take.capitalize()} / {view}',fill='black',font_size=18)
    for j,(label,idx) in enumerate([('Model start',row['ticks'][0]),('Model end',row['ticks'][-1]),
                                    ('Reference start',row['reference_ticks'][0]),('Reference end',row['reference_ticks'][-1])]):
        with Image.open(source/take/'capture'/view/f'{idx:04}.png') as frame:
            canvas.paste(frame.resize((224,168)),(j*240+8,top+26))
        draw.text((j*240+8,top+193),f'{label}   {0.02+idx*.2:.2f} s',fill='black',font_size=14)
canvas.save(here/'duration-bounds.webp',quality=90)
