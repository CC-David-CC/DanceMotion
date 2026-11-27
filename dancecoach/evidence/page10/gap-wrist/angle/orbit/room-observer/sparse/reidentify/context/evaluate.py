"""Score frozen per-camera tracks against the realized motion and render their synchronized replay."""
from pathlib import Path
import hashlib,json,subprocess
import cv2
import numpy as np

here=Path(__file__).resolve().parent
coach=here.parents[8]
out=coach/'site/10/wrist-track'
scores={}
for take in json.loads((here/'protocol.json').read_text())['takes']:
    rig=json.loads((here.parents[3]/take/'cameras.json').read_text())
    motion=coach/rig['trial']/'motion.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig['motion_sha256']
    world=np.load(motion)['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
    for mode in ('single','arm'):
        path=here/f'{take}-{mode}-tracks.json'
        tracks=json.loads(path.read_text())['views']
        rows=[]
        if mode=='arm':
            video=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','640x360','-framerate','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/f'{take}-arm-context.mp4')],stdin=subprocess.PIPE)
        for i,t in enumerate(tracks['front']['ticks']):
            cams=[]; centers=[]; images=[]; pixels=[];visible=[]
            for name in ('front','oblique'):
                cam=rig['views'][name]
                mat=np.array(cam['world_to_camera'])
                ext=np.diag([1,-1,-1,1])@(mat if mat.ndim==2 else mat[t])
                f=np.diag(cam['projection'])[:2]*160
                k=np.array([[f[0],0,160],[0,f[1],160],[0,0,1]])
                cams.append(k@ext[:3]);centers.append(np.linalg.inv(ext)[:3,3])
                v=tracks[name];pixel=np.array(v['pixels'][i]);pixels.append(pixel)
                valid=v['visible'][i] and ((pixel>=0)&(pixel<320)).all()
                visible.append(bool(valid))
                if mode=='arm':
                    image_path=here/take/name/f'{t}.jpg'
                    assert hashlib.sha256(image_path.read_bytes()).hexdigest()==v['image_sha256'][i]
                    img=cv2.imread(str(image_path))
                    truth=cams[-1]@np.r_[world[t],1]
                    cv2.circle(img,tuple(np.rint(truth[:2]/truth[2]).astype(int)),5,(255,255,0),1,cv2.LINE_AA)
                    if valid:cv2.drawMarker(img,tuple(np.rint(pixel).astype(int)),(0,255,255),cv2.MARKER_CROSS,9,1,cv2.LINE_AA)
                    images.append(img)
            error=None
            if all(visible):
                h=cv2.triangulatePoints(*cams,*pixels).ravel()
                if abs(h[3])>1e-10:
                    xyz=h[:3]/h[3]
                    a,b=xyz-centers
                    angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))
                    projected=[m@np.r_[xyz,1] for m in cams]
                    if angle>=1 and all(p[2]>0 and np.linalg.norm(p[:2]/p[2]-xy)<=2 for p,xy in zip(projected,pixels)):
                        error=float(np.linalg.norm(xyz-world[t])*100)
            rows.append(dict(tick=t,visible=visible,error_cm=error))
            if mode=='arm':
                frame=cv2.copyMakeBorder(np.hstack(images),0,40,0,0,cv2.BORDER_CONSTANT)
                caption=f'{t/50:.2f} s    '+('Initial wrist identification' if i==0 else 'No stereo estimate' if error is None else f'Stereo wrist error {error:.1f} cm')
                cv2.putText(frame,caption,(12,346),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1,cv2.LINE_AA)
                video.stdin.write(frame.tobytes())
        if mode=='arm':
            video.stdin.close()
            assert video.wait()==0
        err=[r['error_cm'] for r in rows[1:] if r['error_cm'] is not None]
        scores[f'{take}/{mode}']=dict(tested=len(rows)-1,reported=len(err),within10=sum(e<=10 for e in err),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=rows)
        print(take,mode,len(rows)-1,len(err),sum(e<=10 for e in err))
(here/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
