from pathlib import Path
import json
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
orbit=here.parents[4]
coach=here.parents[9]
anchors={}
for take in ('open713large','right912small','wave914small'):
    rig=json.loads((orbit/take/'cameras.json').read_text())
    joints=np.load(coach/rig['trial']/'motion.npz')['positions_y_up'][0,[16,17,21]][:,[0,2,1]]*[1,-1,1]
    anchors[take]=[]
    for view in ('front','oblique'):
        cam=rig['views'][view]
        m=np.array(cam['projection'])@np.asarray(cam['world_to_camera']).reshape(-1,4,4)[0]
        h=np.c_[joints,np.ones(3)]@m.T
        anchors[take].append(((h[:,:2]/h[:,3:]+[1,-1])*[160,-160]).tolist())
        if take=='open713large':
            for app in ('green','blue'):
                dst=here/'inputs'/take/app/view
                dst.mkdir(parents=True,exist_ok=True)
                for t in range(0,len(rig['time_s']),10):
                    f=f'frame-{t+1:04d}'
                    with Image.open(orbit/take/app/'rgb'/view/(f+'.png')) as im:im.save(dst/(f+'.jpg'),quality=88)
(here/'anchors.json').write_text(json.dumps(anchors,indent=1)+'\n')
