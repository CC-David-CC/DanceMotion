"""Render-free input staging. Export geometry annotations from the first instant only."""
from pathlib import Path
from PIL import Image
import numpy as np
import json,shutil

here=Path(__file__).resolve().parent
orbit=here.parents[3]
coach=here.parents[8]
anchors={}
for take in json.loads((here/'protocol.json').read_text())['takes']:
    rig=json.loads((orbit/take/'cameras.json').read_text())
    state=np.load(coach/rig['trial']/'motion.npz')['positions_y_up'][0,[21,19,17]][:,[0,2,1]]*[1,-1,1]
    anchors[take]=[]
    for v,name in enumerate(('front','oblique')):
        view=rig['views'][name]
        matrix=np.asarray(view['world_to_camera']).reshape(-1,4,4)[0]
        eye=state@matrix[:3,:3].T+matrix[:3,3]
        q=np.c_[eye,np.ones(3)]@np.array(view['projection']).T
        xy=(q[:,:2]/q[:,3:]+[1,-1])*[160,-160]
        folder=here/take/name
        folder.mkdir(exist_ok=True,parents=True)
        if take=='wave914small':
            xy[0]=json.loads((here.parent/'anchors.json').read_text())[take][v]
            for path in (coach/'site/10/wrist-track'/take/name).glob('*.jpg'):shutil.copyfile(path,folder/path.name)
        else:
            for tick in range(0,len(rig['time_s']),10):
                with Image.open(orbit/take/'green/rgb'/name/f'frame-{tick+1:04d}.png') as im:im.save(folder/f'{tick}.jpg',quality=88)
        anchors[take].append(xy.tolist())
(here/'anchors.json').write_text(json.dumps(anchors,indent=2)+'\n')
