import numpy as np
from scipy.optimize import linear_sum_assignment

def box_assignment(boxes,joints):
    if not boxes:return {}
    low,high=joints.min(axis=1),joints.max(axis=1)
    scores=[]
    for x,y,w,h in boxes:
        intersection=np.prod(np.maximum(0,np.minimum([x+w,y+h],high)-np.maximum([x,y],low)),axis=1)
        scores.append(intersection/(w*h+np.prod(high-low,axis=1)-intersection))
    iou=np.array(scores)
    rows,cols=linear_sum_assignment(np.where(iou>=.5,1-iou,1000.))
    return {int(i):int(j) for i,j in zip(rows,cols) if iou[i,j]>=.5}

