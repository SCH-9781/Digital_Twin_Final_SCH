"""Shared Panda approach and grasp trajectories adapted from 55155/DigitalTwin_final."""
import mujoco
import numpy as np

from control import r_down

GRAV = 9.81

FINGER_X = 0.0105       # 닫힌 손가락의 hand x 방향 반폭 (충돌 메시에서 잰 값)
FINGER_BELOW = 0.009    # 손가락 끝이 TCP 아래로 내려오는 길이
HOME_YAW = np.pi / 2    # home 자세의 hand x 방향


def yaw_near(yaw, ref=HOME_YAW):
    """그리퍼는 180° 대칭이므로 손목이 덜 도는 쪽을 고른다."""
    cands = yaw + np.pi * np.arange(-2, 3)
    return cands[np.argmin(np.abs(np.angle(np.exp(1j * (cands - ref)))))]


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def _mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _slerp(q0, q1, s):
    d = np.dot(q0, q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


def seg_minjerk(p0, p1, R0, R1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    q0, q1 = _quat(R0), _quat(R1)

    def fn(t, T):
        x = np.clip(t / T, 0, 1)
        s = 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5
        ds = (30 * x ** 2 - 60 * x ** 3 + 30 * x ** 4) / T
        return p0 + (p1 - p0) * s, (p1 - p0) * ds, _mat(_slerp(q0, q1, s))
    return fn


def seg_hold(p, R):
    p = np.asarray(p, float)
    return lambda t, T: (p, np.zeros(3), R)


def seg_line(p0, u, profile, R):
    p0 = np.asarray(p0, float)

    def fn(t, T):
        s, sd = profile(t)
        return p0 + u * s, u * sd, R
    return fn


def accel_cruise_decel(v, a, d_cruise, a_dec):
    t1, s1 = v / a, v ** 2 / (2 * a)
    t2 = d_cruise / v
    t3, s3 = v / a_dec, v ** 2 / (2 * a_dec)
    total = s1 + d_cruise + s3

    def prof(t):
        if t < t1:
            return 0.5 * a * t ** 2, a * t
        if t < t1 + t2:
            return s1 + v * (t - t1), v
        if t < t1 + t2 + t3:
            tau = t - t1 - t2
            return s1 + d_cruise + v * tau - 0.5 * a_dec * tau ** 2, v - a_dec * tau
        return total, 0.0
    return prof, t1 + t2 + t3, total, t1


class Plan:
    def __init__(self):
        self.segs, self.grip, self.t_end = [], [(0.0, 255.0)], 0.0
        self.marks = {}

    def add(self, T, fn, mark=None):
        if mark:
            self.marks[mark] = self.t_end
        self.segs.append((self.t_end, T, fn))
        self.t_end += T

    def set_grip(self, value, t=None):
        self.grip.append((self.t_end if t is None else t, float(value)))
        self.grip.sort(key=lambda x: x[0])

    def grip_at(self, t):
        g = self.grip[0][1]
        for tg, v in self.grip:
            if t >= tg:
                g = v
        return g

    def command(self, t):
        for t0, T, fn in self.segs:
            if t < t0 + T:
                p, v, R = fn(t - t0, T)
                return p, v, R, self.grip_at(t)
        t0, T, fn = self.segs[-1]
        p, _, R = fn(T, T)
        return p, np.zeros(3), R, self.grip_at(t)


class AlphaPush:
    A_ACC, A_DEC = 4.0, 15.0
    V_MAX = 1.0         # 바닥 높이·옆 방향에서 관절 속도 한계로 낼 수 있는 TCP 속도의 약 90%

    def __init__(self, coef):
        self.c = coef

    def reset(self, env, obs):
        p0, R0 = obs["tcp"]
        b0, g = obs["block_pos"][:2], obs["goal"]
        D = np.linalg.norm(g - b0)
        u2 = (g - b0) / D
        u = np.r_[u2, 0.0]
        R = r_down(yaw_near(np.arctan2(u2[1], u2[0])))
        size = obs["block_size"]
        z = max(0.5 * size[2], FINGER_BELOW + 0.006)
        a = self.A_ACC
        v = 0.8
        stroke = max(D - v*v/(2*a) - v*v/(2*self.c["mu"]*GRAV), 0)
        self.fixed_delay = v/a + stroke/v
        stroke += 0.10  # allow feedback to release later
        p_c = np.r_[b0 - u2 * (size[0] / 2 + FINGER_X + 0.003), z]
        p_pre = p_c - u * 0.05
        above = p_pre + [0, 0, 0.12]
        pl = Plan()
        pl.set_grip(0.0, t=0.0)                                 # 손가락을 닫고 민다
        pl.add(max(1.5, np.linalg.norm(above - p0) / 0.35), seg_minjerk(p0, above, R0, R))
        pl.add(0.8, seg_minjerk(above, p_pre, R, R))
        pl.add(0.6, seg_minjerk(p_pre, p_c, R, R))
        pl.add(0.2, seg_hold(p_c, R))
        prof, T, s_tot, _ = accel_cruise_decel(v, a, stroke, self.A_DEC)
        pl.add(T, seg_line(p_c, u, prof, R), mark="push")
        p_end = p_c + u * s_tot
        pl.add(0.3, seg_hold(p_end, R))
        pl.add(0.8, seg_minjerk(p_end, p_end + np.r_[-0.05 * u2, 0.15], R, R))
        self.plan = pl

    def command(self, t):
        return self.plan.command(t)


class BetaThrow:
    A_ACC, A_DEC = 5.0, 12.0
    H_REL = 0.35        # 놓을 때 공 중심 높이 [m]
    Y_REL = 0.0         # 놓는 지점 y. x 는 바구니 x 와 같게 해서 +y 로 똑바로 던진다
    D_PRE = 0.04        # 놓기 전 등속 구간 [m]
    T_POST = 0.10       # 놓은 뒤 등속 유지 시간 [s] (손가락이 벌어지는 동안)

    def __init__(self, coef):
        self.c = coef

    def reset(self, env, obs):
        p0, R0 = obs["tcp"]
        c, pb, Rb = obs["goal"], obs["ball_pos"], obs["ball_radius"]
        u2 = np.array([0.0, 1.0])
        u = np.r_[u2, 0.0]
        R = r_down(yaw_near(np.arctan2(u2[1], u2[0])))          # 손가락이 진행 방향의 옆으로 벌어진다
        r = np.r_[c[0], self.Y_REL, self.H_REL]
        D = np.linalg.norm(c - r[:2])
        e, kt = self.c["e"], self.c["kt"]
        z0 = self.H_REL - Rb
        t1 = np.sqrt(2 * z0 / GRAV)
        vz2 = e * GRAV * t1
        t2 = (vz2 + np.sqrt(max(vz2 ** 2 - 2 * GRAV * obs["basket_floor"], 0))) / GRAV
        v = D / (t1 + kt * t2)
        self.info = dict(v_plan=float(v), D=float(D), t1=float(t1), t2=float(t2))

        above = pb + [0, 0, 0.12]
        pl = Plan()
        pl.set_grip(255.0, t=0.0)
        pl.add(max(1.5, np.linalg.norm(above - p0) / 0.35), seg_minjerk(p0, above, R0, R))
        pl.add(0.8, seg_minjerk(above, pb, R, R))
        pl.set_grip(0.0)
        pl.add(0.6, seg_hold(pb, R))
        pl.add(0.6, seg_minjerk(pb, above, R, R))
        prof, T, s_tot, t_acc = accel_cruise_decel(v, self.A_ACC, self.D_PRE + v * (self.T_POST + 0.08), self.A_DEC)
        s_acc = v ** 2 / (2 * self.A_ACC)
        ps = r - u * (s_acc + self.D_PRE)
        pl.add(1.5, seg_minjerk(above, ps, R, R))
        pl.add(0.3, seg_hold(ps, R))
        t_throw = pl.t_end
        pl.add(T, seg_line(ps, u, prof, R), mark="throw")
        pl.set_grip(255.0, t=t_throw + t_acc + self.D_PRE / v)  # 놓는 지점 r 에서 손가락을 연다
        p_end = ps + u * s_tot
        pl.add(0.3, seg_hold(p_end, R))
        pl.add(0.8, seg_minjerk(p_end, p_end + np.r_[-0.15 * u2, 0.15], R, R))
        self.release_t = t_throw + t_acc + self.D_PRE / v
        self.plan = pl

    def command(self, t):
        return self.plan.command(t)


POLICIES = {"alpha": AlphaPush, "beta": BetaThrow}
