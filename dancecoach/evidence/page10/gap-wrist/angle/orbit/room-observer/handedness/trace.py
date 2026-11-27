"""Verify native body locations, skin ownership and both detector labels independently."""
from pathlib import Path
import json
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw
import subprocess

here=Path(__file__).resolve().parent
root=here.parents[6]
summary={}
for take in ('right912small','wave914small'):
    folder=here/take
    rig=json.loads((folder/'cameras.json').read_text())
    trial=root/rig['trial']
    motion=np.load(trial/'motion.npz')
    model=mj.MjModel.from_xml_path(str(trial/'actuated_model.xml'));state=mj.MjData(model)
    truth=motion['positions_y_up'][:,20:22][:,:,[0,2,1]]*[1,-1,1]
    native=[]
    for q in motion['realized_qpos']:
        state.qpos[:]=q
        mj.mj_forward(model,state)
        native.append([state.body(f'body_{side}_wrist').xpos.copy() for side in ('left','right')])
    native=np.array(native)
    max_error=float(np.linalg.norm(native-truth,axis=2).max())
    assert max_error<1e-6
    records=[]
    projections={}
    for view,cam in rig['views'].items():
        ext=np.array(cam['world_to_camera'])
        assert np.allclose(np.linalg.det(ext[...,:3,:3]),1,atol=1e-5)
        m=np.array(cam['projection'])@ext
        q=np.concatenate([native,np.ones((*native.shape[:2],1))],axis=2)@m.swapaxes(-1,-2)
        uv=(1+q[:,:,:2]/q[:,:,3:4]*[1,-1])*160
        projections[view]=uv
        for i in range(len(native)):
            p=f'frame-{i+1:04d}.png'
            rgb=np.array(Image.open(folder/'room/rgb'/view/p))
            orig=np.array(Image.open(here.parents[1]/take/'room/rgb'/view/p))
            mask=(rgb[:,:,0]>120)&(rgb[:,:,1]==0)&(rgb[:,:,2]==rgb[:,:,0])
            changed=(rgb!=orig).any(axis=2)
            assert np.array_equal(changed,mask)
            y,x=np.where(mask)
            if len(x):
                center=np.array([x.mean(),y.mean()])
                dist=np.linalg.norm(uv[i]-center,axis=1)
                records.append(dict(tick=i,view=view,pixels=len(x),center=center.tolist(),right_px=dist[1],left_px=dist[0]))
    decisions=[]
    for condition,directory in [('original',here.parent),('marked',here/'observations')]:
        estimates=json.loads((directory/take/'room.json').read_text())
        for r in estimates:
            i=r['tick'];view=r['view']
            ref=projections[view][i]
            for j,side in enumerate(('left','right')):
                p=r['estimate']['points'].get(side+'_wrist')
                if p is None:continue
                uv=np.asarray(p)*320
                ds=np.linalg.norm(ref-uv,axis=1)
                decisions.append(dict(condition=condition,view=view,side=side,tick=i,xy=uv.tolist(),own_px=ds[j],opposite_px=ds[1-j]))
    out=dict(native_max_error_m=max_error,views={})
    for view in projections:
        seen=[r for r in records if r['view']==view]
        out['views'][view]=dict(marker_visible=len(seen),total=len(native),closer_to_right=sum(r['right_px']<r['left_px'] for r in seen).item(),
            median_right_px=float(np.median([r['right_px'] for r in seen])),max_right_px=float(max(r['right_px'] for r in seen)))
        for condition in ('original','marked'):
            obs=[r for r in decisions if r['view']==view and r['condition']==condition]
            out['views'][view][condition]=dict(reported=len(obs),closer_to_opposite=int(sum(r['own_px']>r['opposite_px'] for r in obs)))
    (folder/'trace.json').write_text(json.dumps(dict(markers=records,landmarks=decisions),separators=(',',':'))+'\n')
    summary[take]=out
    video=root/'site/10/camera-gap'/f'hand-audit-{take}.mp4'
    with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x346','-r','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE) as enc:
        for i in range(0,len(native),10):
            canvas=Image.new('RGB',(640,346))
            draw=ImageDraw.Draw(canvas)
            for col,view in enumerate(('front','oblique')):
                panel=Image.open(folder/'room/rgb'/view/f'frame-{1+i:04d}.png').convert('RGB')
                pen=ImageDraw.Draw(panel)
                for r in decisions:
                    if (r['tick'],r['view'],r['condition'])!=(i,view,'marked'):continue
                    x,y=r['xy'];color='yellow' if r['side']=='right' else 'cyan'
                    pen.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
                    pen.text((x+6,y-7),r['side'][0].upper(),fill=color,stroke_width=1,stroke_fill='black')
                canvas.paste(panel,(320*col,26));draw.text((320*col+4,5),view+' camera',fill='white')
            enc.stdin.write(canvas.tobytes())
        enc.stdin.close();assert enc.wait()==0
(here/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
