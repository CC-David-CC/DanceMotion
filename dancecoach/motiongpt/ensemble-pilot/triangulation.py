"""Triangulate pixel observations with calibrated 3-by-4 camera matrices."""
import numpy as np

def triangulate(samples):
    equations=[]
    for matrix,point in samples:
        equations.extend([point[0]*matrix[2]-matrix[0],point[1]*matrix[2]-matrix[1]])
    _,_,vectors=np.linalg.svd(equations)
    w=vectors[-1]
    if abs(w[3])<1e-10:return None
    world=w/w[3]
    if any(matrix[2]@world<=0 for matrix,_ in samples):return None
    return world[:3]
