"""Task 2 베이스라인 환경: 무작위 초기화, 접촉 이벤트 기록, 성공 판정.

관측은 정답 상태(privileged state). 3DGS 기반 인지는 나중에 obs 를 바꿔 끼운다.
"""
import mujoco
import numpy as np

from control import ARM_JOINTS, HOME
from scene import build

# 무작위화 범위 (과제 필수: 목표 위치, 로봇 시작 자세)
RAND = {
    "alpha_dist": (0.12, 0.26),         # 블록 시작점 -> 목표 거리 [m]
    "alpha_angle_deg": (70.0, 110.0),   # 밀기 방향 (90° = +y)
    "beta_x": (0.45, 0.65),             # 바구니 중심 x [m]
    "beta_y": (0.32, 0.50),             # 바구니 중심 y [m] (= 놓는 지점 y=0 에서의 거리)
    "start_joint_noise": 0.2,           # home 자세에 더하는 관절별 균등 노이즈 [rad]
}

# 성공 조건
SUCCESS = {
    "alpha_radius": 0.03,               # 블록 중심이 목표에서 3 cm 이내
    "alpha_rest_speed": 0.005,          # 멈춤 판정 속도 [m/s]
    "beta_vz_max": 0.05,                # 놓는 순간 TCP 수직속도 한계 [m/s]
    "beta_vxy_min": 0.20,               # 놓는 순간 TCP 수평속도 하한 [m/s]
}


class Task2Env:
    def __init__(self, task, twin, render=None, size=(640, 480), fps=30):
        assert task in ("alpha", "beta")
        self.task, self.twin = task, twin
        self.model, self.info = build(twin)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.dt = m.opt.timestep
        jid = [m.joint(j).id for j in ARM_JOINTS]
        self.arm_qadr = m.jnt_qposadr[jid]
        self.finger_qadr = [m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)]
        self.block_q = m.jnt_qposadr[m.joint("block_free").id]
        self.block_d = m.jnt_dofadr[m.joint("block_free").id]
        self.ball_q = m.jnt_qposadr[m.joint("ball_free").id]
        self.ball_d = m.jnt_dofadr[m.joint("ball_free").id]
        self.basket_mid = m.body_mocapid[m.body("basket").id]
        self.goal_mid = m.body_mocapid[m.body("goal").id]
        self.tcp = m.site("tcp").id
        link0 = m.body("link0").id
        self.robot_geoms = m.body_rootid[m.geom_bodyid] == link0
        self.g_floor = m.geom("floor").id
        self.g_block = m.geom("block").id
        self.g_ball = m.geom("ball").id
        self.basket_geoms = np.zeros(m.ngeom, bool)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == m.body("basket").id:
                self.basket_geoms[g] = True
        self.renderer = None
        self.record = False
        if render:
            self.renderer = mujoco.Renderer(m, height=size[1], width=size[0])
            self.cam = render
            self.frame_every = max(1, int(round(1 / (fps * self.dt))))
        self.frames = []

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # ---------- 상태 ----------
    @property
    def t(self):
        return self.data.time

    def q_arm(self):
        return self.data.qpos[self.arm_qadr].copy()

    def tcp_pose(self):
        return self.data.site_xpos[self.tcp].copy(), self.data.site_xmat[self.tcp].reshape(3, 3).copy()

    def tcp_vel(self):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.tcp, v, 0)
        return v[3:]

    def block_pos(self):
        return self.data.qpos[self.block_q:self.block_q + 3].copy()

    def block_vel(self):
        return self.data.qvel[self.block_d:self.block_d + 3].copy()

    def ball_pos(self):
        return self.data.qpos[self.ball_q:self.ball_q + 3].copy()

    def ball_vel(self):
        return self.data.qvel[self.ball_d:self.ball_d + 3].copy()

    # ---------- 초기화 ----------
    def reset(self, seed):
        m, d = self.model, self.data
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(m, d)
        L = self.info["layout"]
        b0 = np.array(L["block_xy"], float)
        yaw = 0.0
        if self.task == "alpha":
            dist = rng.uniform(*RAND["alpha_dist"])
            ang = np.deg2rad(rng.uniform(*RAND["alpha_angle_deg"]))
            self.goal = b0 + dist * np.array([np.cos(ang), np.sin(ang)])
            yaw = ang                                   # 블록 면이 밀기 방향을 향하게 둔다
            d.mocap_pos[self.basket_mid] = [*L["basket_park"], 0]
            d.mocap_pos[self.goal_mid] = [*self.goal, 0]
        else:
            self.goal = np.array([rng.uniform(*RAND["beta_x"]), rng.uniform(*RAND["beta_y"])])
            d.mocap_pos[self.basket_mid] = [*self.goal, 0]
            d.mocap_pos[self.goal_mid] = [*self.goal, self.info["basket_wall"]]

        half = self.info["block_half"]
        d.qpos[self.block_q:self.block_q + 7] = [*b0, half[2], np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        R = self.info["ball_radius"]
        d.qpos[self.ball_q:self.ball_q + 7] = [*L["ball_xy"], self.info["pedestal_top"] + R, 1, 0, 0, 0]

        # 로봇 시작 자세: home + 관절 노이즈, 충돌이면 다시 뽑는다
        lo, hi = m.jnt_range[[m.joint(j).id for j in ARM_JOINTS]].T
        for _ in range(200):
            q = np.clip(HOME + rng.uniform(-1, 1, 7) * RAND["start_joint_noise"], lo, hi)
            d.qpos[self.arm_qadr] = q
            d.qpos[self.finger_qadr] = 0.04
            mujoco.mj_forward(m, d)
            if not self._robot_in_contact():
                break
        else:
            raise RuntimeError("충돌 없는 시작 자세를 못 찾음")
        self.q_start = q.copy()
        d.ctrl[:7] = q
        d.ctrl[7] = 255
        for _ in range(int(0.2 / self.dt)):          # 물체 안착
            mujoco.mj_step(m, d)
        d.time = 0.0
        self.frames = []
        self.ev = dict(touched=False, last_contact_t=None, release=None, lifted=False,
                       floor_bounces=0, bounce_pts=[], basket_t=None, bounces_before_basket=None,
                       second_impact=None, touched_after_release=False, robot_floor=False)
        self._prev = dict(ball_floor=False, ball_basket=False)
        return self.obs()

    def obs(self):
        return dict(goal=self.goal.copy(), block_pos=self.block_pos(), ball_pos=self.ball_pos(),
                    block_size=2 * self.info["block_half"], ball_radius=self.info["ball_radius"],
                    basket_floor=self.info["basket_wall"], q=self.q_arm(), tcp=self.tcp_pose())

    # ---------- 접촉 ----------
    def _contact_pairs(self):
        n = self.data.ncon
        if n == 0:
            return np.zeros((0, 2), int)
        return np.array(self.data.contact.geom[:n])

    def _robot_in_contact(self):
        gp = self._contact_pairs()
        return bool(np.any(self.robot_geoms[gp[:, 0]] | self.robot_geoms[gp[:, 1]])) if len(gp) else False

    def _has(self, gp, mask_a, mask_b):
        if not len(gp):
            return False
        a0, a1 = mask_a[gp[:, 0]], mask_a[gp[:, 1]]
        b0, b1 = mask_b[gp[:, 0]], mask_b[gp[:, 1]]
        return bool(np.any((a0 & b1) | (a1 & b0)))

    def _mask(self, gid):
        mk = np.zeros(self.model.ngeom, bool)
        mk[gid] = True
        return mk

    # ---------- 진행 ----------
    def step(self, ctrl):
        d = self.data
        d.ctrl[:] = ctrl
        mujoco.mj_step(self.model, d)
        self._track()
        if self.record and self.renderer is not None and (int(round(d.time / self.dt)) % self.frame_every == 0):
            self.renderer.update_scene(d, camera=self.cam)
            self.frames.append(self.renderer.render().copy())

    def _track(self):
        gp = self._contact_pairs()
        ev, t = self.ev, self.t
        robot = self.robot_geoms
        floor = self._mask(self.g_floor)
        if self._has(gp, robot, floor):
            ev["robot_floor"] = True
        if self.task == "alpha":
            if self._has(gp, robot, self._mask(self.g_block)):
                ev["touched"] = True
                ev["last_contact_t"] = t
                ev["release_v"] = float(np.linalg.norm(self.block_vel()[:2]))
            return
        # beta
        ball = self._mask(self.g_ball)
        robot_ball = self._has(gp, robot, ball)
        ball_floor = self._has(gp, ball, floor)
        ball_basket = self._has(gp, ball, self.basket_geoms)
        bp = self.ball_pos()
        if robot_ball and bp[2] > self.info["pedestal_top"] + self.info["ball_radius"] + 0.03:
            ev["lifted"] = True
        if ev["lifted"] and ev["release"] is None and not robot_ball:
            ev["release"] = dict(t=t, tcp_v=self.tcp_vel().tolist(), ball_v=self.ball_vel().tolist(),
                                 ball_p=bp.tolist(), tcp_p=self.tcp_pose()[0].tolist())
        if ev["release"] is not None:
            if robot_ball:
                ev["touched_after_release"] = True
            if ball_floor and not self._prev["ball_floor"]:
                ev["floor_bounces"] += 1
                ev["bounce_pts"].append(bp[:2].tolist())
                if ev["floor_bounces"] == 2 and ev["second_impact"] is None:
                    ev["second_impact"] = bp[:2].tolist()
            if ball_basket and not self._prev["ball_basket"] and ev["basket_t"] is None:
                ev["basket_t"] = t
                ev["bounces_before_basket"] = ev["floor_bounces"]
                if ev["second_impact"] is None and ev["floor_bounces"] >= 1:
                    ev["second_impact"] = bp[:2].tolist()
        self._prev.update(ball_floor=ball_floor, ball_basket=ball_basket)

    def settled(self):
        if self.task == "alpha":
            return np.linalg.norm(self.block_vel()) < SUCCESS["alpha_rest_speed"] and self.ev["touched"]
        return np.linalg.norm(self.ball_vel()) < 0.01 and self.ev["release"] is not None

    # ---------- 판정 ----------
    def result(self):
        ev = self.ev
        if self.task == "alpha":
            p = self.block_pos()
            err = float(np.linalg.norm(p[:2] - self.goal))
            rest = float(np.linalg.norm(self.block_vel())) < SUCCESS["alpha_rest_speed"]
            released = ev["touched"] and not self._has(self._contact_pairs(), self.robot_geoms,
                                                        self._mask(self.g_block))
            ok = err < SUCCESS["alpha_radius"] and rest and released
            signed = float(np.dot(p[:2] - self.goal, self._push_dir())) if ev["touched"] else None
            return dict(success=bool(ok), err=err, err_along=signed, at_rest=bool(rest),
                        released=bool(released), release_v=ev.get("release_v"),
                        robot_floor=ev["robot_floor"], final=p.tolist(), goal=self.goal.tolist())
        bp = self.ball_pos()
        W, H = self.info["basket_inner"], self.info["basket_height"]
        rel = bp[:2] - self.goal
        in_basket = bool(np.all(np.abs(rel) < W / 2) and bp[2] < H + self.info["ball_radius"])
        r = ev["release"]
        horiz = False
        if r is not None:
            v = np.array(r["tcp_v"])
            horiz = abs(v[2]) < SUCCESS["beta_vz_max"] and np.linalg.norm(v[:2]) >= SUCCESS["beta_vxy_min"]
        one_bounce = ev["bounces_before_basket"] == 1
        ok = in_basket and one_bounce and horiz and not ev["touched_after_release"]
        imp_err = None
        if ev["second_impact"] is not None:
            imp_err = float(np.linalg.norm(np.array(ev["second_impact"]) - self.goal))
        return dict(success=bool(ok), in_basket=in_basket, one_bounce=bool(one_bounce),
                    bounces_before_basket=ev["bounces_before_basket"], horizontal_release=bool(horiz),
                    touched_after_release=ev["touched_after_release"], release=r,
                    bounce_pts=ev["bounce_pts"], second_impact=ev["second_impact"],
                    second_impact_err=imp_err, robot_floor=ev["robot_floor"],
                    final=bp.tolist(), goal=self.goal.tolist())

    def _push_dir(self):
        b0 = np.array(self.info["layout"]["block_xy"])
        u = self.goal - b0
        return u / np.linalg.norm(u)
