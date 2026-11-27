"""Camera and pose inputs for the retained two-view wave trial."""
import numpy as np
from paired_arm import bank, read

folder = bank.parent/'planted-wave/composed-half-speed'
views = ('front','oblique')
cameras = read(folder/'camera-matrices.json')
poses = {(r['view'],r['tick']):r['poses'] for r in read(folder/'vitpose-native.json')['rows']}
ks, extrinsics, matrices = [], [], []
for view in views:
    camera = cameras[view]
    assert camera['resolution']==[320,320]
    projection = np.array(camera['projection'])
    k = np.array([[160*projection[0,0],0,160],[0,160*projection[1,1],160],[0,0,1]])
    e = np.diag([1,-1,-1,1]) @ np.array(camera['world_to_camera'])
    ks.append(k.tolist())
    extrinsics.append(e)
    matrices.append(k@e[:3])
relative = extrinsics[1] @ np.linalg.inv(extrinsics[0])
cal = dict(k=ks,r=relative[:3,:3].tolist(),t=(1000*relative[:3,3]).tolist(),sizes=[[320,320]]*2,d=[[0]*5]*2)


def measure(arm):
    depth = 100*(extrinsics[0] @ np.r_[arm[-1],1])[2]
    reach = 100*np.linalg.norm(arm[-1]-arm[0])/np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()
    return [depth,reach]


