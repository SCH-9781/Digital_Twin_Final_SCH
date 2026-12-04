"""TCP 목표(위치·속도·자세) -> 관절 위치 명령.

Menagerie Panda 의 관절 actuator 는 PD 위치 서보다: tau = kp (u - q) - kv qdot.
기준 관절각 q_ref 를 미분 IK 로 적분하고 u = q_ref + (kv/kp) qd_ref 를 보내면
tau = kp (q_ref - q) + kv (qd_ref - qdot) 가 되어 속도 지연 없이 궤적을 따라간다.
"""
import mujoco
import numpy as np

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
QD_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])   # Franka 관절 속도 한계 [rad/s]


def r_down(yaw):
    """그리퍼가 바닥을 향하고 hand x 축이 yaw 방향인 자세 (열 = hand x, y, z)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]])


def rot_err(R, R_des):
    return 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))


class IKController:
    def __init__(self, model, site="tcp", kp=30.0, kr=30.0, damping=0.03, k_null=2.0):
        self.m = model
        self.dk = mujoco.MjData(model)
        self.sid = model.site(site).id
        jid = [model.joint(j).id for j in ARM_JOINTS]
        self.qadr = model.jnt_qposadr[jid]
        self.dadr = model.jnt_dofadr[jid]
        self.lo, self.hi = model.jnt_range[jid].T
        act = [model.actuator(f"actuator{i}").id for i in range(1, 8)]
        self.ratio = model.actuator_biasprm[act, 2] / model.actuator_biasprm[act, 1]   # kv/kp
        self.kp, self.kr, self.lam, self.k_null = kp, kr, damping, k_null
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))

    def reset(self, q):
        self.q_ref = np.array(q, float)
        self.qd_ref = np.zeros(7)

    def fk(self, q):
        self.dk.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.dk)
        return self.dk.site_xpos[self.sid].copy(), self.dk.site_xmat[self.sid].reshape(3, 3).copy()

    def step(self, p_des, v_des, R_des, dt):
        p, R = self.fk(self.q_ref)
        mujoco.mj_comPos(self.m, self.dk)
        mujoco.mj_jacSite(self.m, self.dk, self.jacp, self.jacr, self.sid)
        J = np.vstack([self.jacp[:, self.dadr], self.jacr[:, self.dadr]])
        twist = np.r_[v_des + self.kp * (p_des - p), self.kr * rot_err(R, R_des)]
        JJt = J @ J.T + self.lam ** 2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, twist)
        N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
        dq += N @ (self.k_null * (HOME - self.q_ref))
        scale = np.max(np.abs(dq) / QD_MAX)
        if scale > 1:
            dq /= scale
        self.q_ref = np.clip(self.q_ref + dq * dt, self.lo, self.hi)
        self.qd_ref = dq
        return self.q_ref + self.ratio * dq
