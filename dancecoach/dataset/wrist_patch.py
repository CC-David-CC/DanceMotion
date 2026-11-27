"""Follow one supplied wrist mark using only subsequent camera images."""
import cv2
import numpy as np


def track(files, seed, adaptive, frame_ids=None):
    mark = np.float32(seed)
    radius = 6
    search = 18
    rows = []
    for i,path in enumerate(files):
        image = path if isinstance(path,np.ndarray) else cv2.imread(str(path))
        if i==0:
            patch = cv2.getRectSubPix(image,(2*radius+1,2*radius+1),tuple(mark))
            confidence = 1.
        else:
            center = mark
            if frame_ids is not None and i >= 2 and frame_ids[i]-frame_ids[i-1] > 1:
                velocity = (mark-np.asarray(rows[-2]['xy']))/(frame_ids[i-1]-frame_ids[i-2])
                center = np.clip(mark+velocity*(frame_ids[i]-frame_ids[i-1]),
                                 [radius,radius], [image.shape[1]-1-radius,image.shape[0]-1-radius])
            x,y = np.rint(center).astype(int)
            x0,y0 = max(0,x-radius-search),max(0,y-radius-search)
            crop = image[y0:y+radius+search+1,x0:x+radius+search+1]
            matches = cv2.matchTemplate(crop,patch,cv2.TM_CCOEFF_NORMED)
            _,confidence,_,(dx,dy) = cv2.minMaxLoc(matches)
            if confidence<.65:break
            mark = np.float32([x0+dx+radius,y0+dy+radius])
            if adaptive:
                current = cv2.getRectSubPix(image,(2*radius+1,2*radius+1),tuple(mark))
                patch = cv2.addWeighted(patch,.9,current,.1,0)
        rows.append(dict(frame=i,xy=mark.tolist(),correlation=confidence))
    return rows
