"""Finite-horizon joint-motor feedback around the loaded MuJoCo state."""
import mujoco as mj
import numpy as np


class ContactLQR:
    def __init__(self,m):
        self.probe=mj.MjData(m)
        n=2*m.nv
        self.a=np.zeros((n,n))
        self.b=np.zeros((n,m.nu))
        self.gain=np.zeros((m.nu,n))
        self.effort=np.diag(1/m.actuator_forcerange[:,1]**2)
        self.ident=np.eye(n)

    def update(self,m,d,ids,dofs,gains):
        mj.mj_copyData(self.probe,m,d)
        mj.mjd_transitionFD(m,self.probe,.00001,False,self.a,self.b,None,None)
        # Linearization includes the existing posture spring. Feedback is an
        # additional bounded joint effort, with no input columns for the root.
        self.a[:,dofs]-=self.b*gains
        a=self.ident.copy()
        b=np.zeros_like(self.b)
        for _ in range(10):
            b=self.a@b+self.b
            a=self.a@a
        jac=np.empty((len(ids),3,m.nv))
        for i,body in enumerate(ids):
            mj.mj_jacBody(m,d,jac[i],None,body)
        jac=jac.reshape(-1,m.nv)
        q=np.diag(np.r_[np.full(m.nv,.03),np.full(m.nv,.002)])
        q[:m.nv,:m.nv]+=jac.T@jac*80
        value=q.copy()
        for _ in range(35):
            cross=b.T@value@a
            gain=np.linalg.solve(self.effort+b.T@value@b,cross)
            value=q+a.T@value@a-cross.T@gain
            value=(value+value.T)*.5
        self.gain=gain
