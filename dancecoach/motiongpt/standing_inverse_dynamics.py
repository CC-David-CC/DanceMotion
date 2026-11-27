"""Free-root computed torque for standing references with loaded feet."""
import mujoco as mj
import numpy as np


class StandingInverseDynamics:
    def __init__(self, model, data, feet, dofs):
        self.model = model
        self.feet = feet
        self.dofs = dofs
        self.home = data.xpos[feet].copy()
        self.last_j = None
        self.force = np.zeros(model.nv)
        self.step = model.opt.timestep
        self.kp = np.full(model.nv, 160.)
        self.kp[:6] = 100.
        for side in ("left","right"):
            for joint, width in (("shoulder",3),("elbow",1)):
                index = model.joint(f"joint_{side}_{joint}").dofadr[0]
                self.kp[index:index+width] = 600.
        self.kd = 2*np.sqrt(self.kp)
        # Joint acceleration can adapt to support; prioritize root orientation and arms.
        self.compliance = np.where(self.kp == 600., .08, 1.)
        self.compliance[:6] = .08
        self.previous_speed = np.zeros(model.nv)

    def apply(self, data, error, target_speed, load):
        m = self.model
        j = np.zeros((2,6,m.nv))
        for i,foot in enumerate(self.feet):
            mj.mj_jacBody(m,data,j[i,:3],j[i,3:],foot)
        drift = np.zeros((2,6)) if self.last_j is None else (j-self.last_j) @ data.qvel / self.step
        self.last_j = j
        active = load > .02*m.body_mass.sum()*abs(m.opt.gravity[2])
        speed_change = np.clip((target_speed-self.previous_speed)/self.step,-180.,180.)
        self.previous_speed[:] = target_speed
        if not active.any():
            return
        desired = self.kp*error + self.kd*(target_speed-data.qvel) + speed_change
        constraint = j[active].reshape(-1,m.nv)
        foot_acc = -20*(constraint @ data.qvel) - drift[active].ravel()
        foot_acc.reshape(-1,6)[:,:3] += 50*(self.home[active]-data.xpos[self.feet][active])
        weighted = constraint*self.compliance
        desired += weighted.T @ np.linalg.solve(weighted @ constraint.T + np.eye(len(constraint))*1e-6,
                                                foot_acc-constraint @ desired)
        mj.mj_mulM(m,data,self.force,desired)
        self.force += data.qfrc_bias - data.qfrc_passive
        # Choose support wrenches satisfying the six unactuated root equations.
        # Small moment weights favor forces through the stance over pure foot torques.
        leverage = np.tile([1.,1.,1.,.035,.07,.035],active.sum())
        root = constraint[:,:6].T * leverage
        wrench = leverage * np.linalg.lstsq(root,self.force[:6],rcond=1e-9)[0]
        torque = (self.force - constraint.T @ wrench)[self.dofs]
        data.ctrl[:] = torque - m.actuator_biasprm[:,2]*data.actuator_velocity

    def feedforward(self, data, speed, load, motors):
        """Motor feedforward for gravity and moving arms with the PD servos retained."""
        model = self.model
        acc = np.zeros(model.nv)
        arm_dofs = self.dofs[motors]
        alpha = self.step/(.03+self.step)
        acc[arm_dofs] = np.clip((speed[arm_dofs]-self.previous_speed[arm_dofs]) * alpha/self.step,-150.,150.)
        self.previous_speed[arm_dofs] += self.step*acc[arm_dofs]
        if load.sum() <= 20:
            return
        mj.mj_mulM(model,data,self.force,acc)
        self.force += data.qfrc_bias
        # Allocate predicted reaction to the two stance feet at floor level.
        # The motor servo and the simulated contact solver still govern actual motion.
        jac = np.empty((2,6,model.nv))
        for i,foot in enumerate(self.feet):
            point = data.xpos[foot].copy()
            point[2] = 0.
            mj.mj_jac(model,data,jac[i,:3],jac[i,3:],point,foot)
        flat = jac.reshape(-1,model.nv)
        leverage = np.repeat(np.sqrt(np.maximum(load/load.sum(),.001)),6) * np.tile([1.,1.,1.,.05,.03,.03],2)
        base = flat[:,:6].T * leverage
        wrench = leverage * np.linalg.lstsq(base,self.force[:6],rcond=1e-9)[0]
        data.ctrl[:] += (self.force-flat.T@wrench)[self.dofs]
