"""Bilateral knee flexion in radians from hip, knee and ankle centres."""
import numpy as np


def knee_angles(pose):
    thigh=pose[:,4:6]-pose[:,1:3]
    shin=pose[:,7:9]-pose[:,4:6]
    cosine=(thigh*shin).sum(-1)/(np.linalg.norm(thigh,axis=2)*np.linalg.norm(shin,axis=2))
    return np.arccos(np.clip(cosine,-1,1))
