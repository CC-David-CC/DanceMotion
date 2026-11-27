"""One CPU pose estimator behind a user-private Unix socket."""
import hashlib
import io
import json
from pathlib import Path
import socketserver
import time

import mediapipe as mp
import numpy as np
from PIL import Image
from mediapipe.tasks.python import vision

MODEL = Path(__file__).with_name('pose_landmarker_lite.task')
SOCKET = Path('/run/dancecoach-live-pose/infer.sock')
LANDMARKS = {'left_shoulder':11,'right_shoulder':12,'left_elbow':13,'right_elbow':14,
             'left_wrist':15,'right_wrist':16}


def arm_candidates(estimator, rgb, x0=0, y0=0, full_shape=None):
    height,width=rgb.shape[:2]
    full_height,full_width=(height,width) if full_shape is None else full_shape
    result=estimator.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)))
    candidates=[]
    for landmarks in result.pose_landmarks:
        points={}
        for name,idx in LANDMARKS.items():
            p=landmarks[idx]
            if min(p.presence,p.visibility)>=.5 and 0<=p.x<=1 and 0<=p.y<=1:
                points[name]=[round((x0+p.x*width)/full_width,5),round((y0+p.y*height)/full_height,5)]
        candidates.append(points)
    return candidates


def search_second(estimator,rgb,first):
    """Search a lateral region excluding both shoulders of the initial detection."""
    width=rgb.shape[1]
    if not all(k in first for k in ('left_shoulder','right_shoulder')):
        return None
    xs=sorted(first[k][0] for k in ('left_shoulder','right_shoulder'))
    margin=max(.06,xs[1]-xs[0])
    start,end=0,width
    if sum(xs)<1:
        start=round(width*(xs[1]+margin))
    else:
        end=round(width*(xs[0]-margin))
    if end-start < width/3:
        return None
    for points in arm_candidates(estimator,rgb[:,start:end],x0=start,full_shape=rgb.shape[:2]):
        if all(k in points for k in ('left_shoulder','right_shoulder')) and len(points)>=4:
            return points
    return None


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(2)
        try:
            length = int.from_bytes(self.rfile.read(4), 'big')
            extended=bool(length & (1<<31))
            length &= (1<<31)-1
            if not 0 < length <= 128*1024:
                raise ValueError()
            with Image.open(io.BytesIO(self.rfile.read(length)), formats=['JPEG']) as image:
                if max(image.size) > 2048:
                    raise ValueError()
                rgb = np.asarray(image.convert('RGB'))
            start = time.monotonic()
            candidates=arm_candidates(estimator,rgb)
            center_found=False
            side_regions=[]
            if extended and not candidates:
                h,w=rgb.shape[:2]
                x,y=w//4,h//4
                crop=rgb[y:h-y,x:w-x]
                candidates=arm_candidates(estimator,crop,x,y,(h,w))
                center_found=bool(candidates)
                # A center crop can cut through the body and hallucinate a
                # shoulder at its edge. Prefer a view containing the torso.
                centered=any(.30 < point[0] < .70 for pose in candidates
                             for name,point in pose.items() if name.endswith('_shoulder'))
                if not centered and len(candidates)<2:
                    center_candidates=candidates
                    candidates=[]
                    # Search disjoint halves so simultaneous performers on
                    # opposite edges remain separate in full-image coordinates.
                    for label,left,right in [('left',0,w//2),('right',w//2,w)]:
                        if left==right:
                            continue
                        poses=arm_candidates(estimator,rgb[y:h-y,left:right],left,y,(h,w))
                        for points in poses:
                            if all(side+'_shoulder' in points for side in ('left','right')):
                                candidates.append(points)
                                side_regions.append(label)
                        if len(candidates)>=2:
                            candidates=candidates[:2]
                            side_regions=side_regions[:2]
                            break
                    if candidates:
                        center_found=False
                    else:
                        candidates=center_candidates
            recovered=False
            if extended and len(candidates)==1 and not side_regions:
                second=search_second(estimator,rgb,candidates[0])
                if second:
                    candidates.append(second)
                    recovered=True
            reply = dict(model='mediapipe-pose-lite-v1', producer=producer, crop_search=extended, detected=bool(candidates), size=[rgb.shape[1],rgb.shape[0]],
                         detected_up_to_two=len(candidates), points=candidates[0] if len(candidates)==1 else {},
                         inference_ms=round(1000*(time.monotonic()-start)))
            if extended:
                reply['second_from_crop']=recovered
                reply['center_from_crop']=center_found
                if side_regions:
                    reply['side_crop_regions']=side_regions
            if len(candidates)==2:
                reply['candidates'] = candidates
        except (ValueError, OSError, Image.DecompressionBombError):
            reply = dict(error='unreadable frame')
        self.wfile.write(json.dumps(reply,separators=(',',':')).encode()+b'\n')


if __name__ == '__main__':
    producer = dict(model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    mediapipe_version=mp.__version__)
    SOCKET.unlink(missing_ok=True)
    options = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_poses=2)
    with vision.PoseLandmarker.create_from_options(options) as estimator, socketserver.UnixStreamServer(str(SOCKET), Handler) as server:
        server.serve_forever()
