"""Task 2 장면: Menagerie Panda + 트윈 바닥·블록·공 + 공 받침대 + 바구니(mocap) + 목표 표시(mocap)."""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PANDA_XML = HERE / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"

# 로봇 베이스 원점 기준 배치 [m]. 밀기·던지기는 +y 방향(로봇 기준 옆, joint1 회전)으로 한다.
# Franka 관절 속도 한계에서 TCP 최고속도가 바깥쪽(반경) 방향은 0.5~0.7 m/s, 옆 방향은 1.0~1.4 m/s.
LAYOUT = {
    "block_xy": [0.50, -0.20],
    "ball_xy": [0.30, -0.35],
    "pedestal_h": 0.10,
    "pedestal_half": 0.03,
    "basket_park": [-0.6, 0.6],     # 쓰지 않을 때 로봇 뒤로 치워 둔다
}

G = mujoco.mjtGeom


def lookat_quat(pos, target):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    if np.linalg.norm(x) < 1e-6:            # 바로 위에서 내려다보는 카메라: 화면 위쪽 = +x
        x = np.cross([1, 0, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], axis=1).flatten())
    return q


def build(twin):
    if not PANDA_XML.exists():
        raise FileNotFoundError(f"{PANDA_XML} 없음. README의 Menagerie 받기 명령을 먼저 실행")
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    spec.option.timestep = twin["timestep"]
    spec.option.cone = (mujoco.mjtCone.mjCONE_ELLIPTIC if twin["cone"] == "elliptic"
                        else mujoco.mjtCone.mjCONE_PYRAMIDAL)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    # 실제 Franka 제어기처럼 중력 보상 (관절 PD 는 Menagerie 그대로)
    for b in spec.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    # 로봇 접촉은 감쇠 있는 기본 접촉 + 마찰 1 로 고정 (공의 반발용 강한 접촉이 손가락 파지에 끼지 않게)
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.priority = 2
            g.solref = [0.02, 1.0]
            g.friction = [1.0, 0.005, 0.0001]
    spec.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034], size=[0.004, 0, 0],
                               rgba=[1, 0, 0, 0.6], group=5)

    wb = spec.worldbody
    wb.add_light(pos=[0.6, -0.6, 2.5], dir=[-0.1, 0.3, -1], castshadow=True)
    wb.add_light(pos=[-0.5, 0.8, 2.0], dir=[0.4, -0.3, -1], castshadow=False)

    # 바닥: Task 1 에서 보정한 재질. 마찰·반발은 블록/공 geom 이 우선순위로 정한다
    rgb = np.array(twin["floor"]["rgb"])
    spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=rgb, rgb2=rgb * 0.88,
                     width=512, height=512)
    mat = spec.add_material(name="floor_mat", texrepeat=[8, 8], texuniform=True, reflectance=0.03)
    tex = list(mat.textures)
    tex[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    mat.textures = tex
    wb.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[3, 3, 0.05], material="floor_mat",
                friction=[1.0, 0.005, 0.0001], priority=0)

    # 블록
    bk = twin["block"]
    half = np.array(bk["size"]) / 2
    body = wb.add_body(name="block", pos=[*LAYOUT["block_xy"], half[2]])
    body.add_freejoint(name="block_free")
    body.add_geom(name="block", type=G.mjGEOM_BOX, size=half, mass=bk["mass"],
                  friction=[bk["friction"], 0.005, 0.0001], solref=bk["solref"], priority=1,
                  rgba=bk["rgba"])

    # 공 받침대 + 공
    ph, pa = LAYOUT["pedestal_h"], LAYOUT["pedestal_half"]
    bx, by = LAYOUT["ball_xy"]
    wb.add_geom(name="pedestal", type=G.mjGEOM_BOX, pos=[bx, by, ph / 2], size=[pa, pa, ph / 2],
                rgba=[0.5, 0.5, 0.5, 1])
    bl = twin["ball"]
    R, M = bl["radius"], bl["mass"]
    I = (2 / 3 if bl["hollow"] else 2 / 5) * M * R ** 2
    body = wb.add_body(name="ball", pos=[bx, by, ph + R])
    body.mass, body.inertia, body.explicitinertial = M, [I, I, I], True
    body.ipos, body.iquat = [0, 0, 0], [1, 0, 0, 0]      # 지정 안 하면 무게중심이 엉뚱한 곳에 잡힌다
    body.add_freejoint(name="ball_free")
    body.add_geom(name="ball", type=G.mjGEOM_SPHERE, size=[R, 0, 0], density=0,
                  friction=[bl["friction"], 0.005, 0.0001], solref=bl["solref"], priority=1,
                  rgba=bl["rgba"])

    # 바구니 (mocap: 에피소드마다 위치만 옮긴다)
    bs = twin["basket"]
    W, H, t = bs["inner"], bs["height"], bs["wall"]
    body = wb.add_body(name="basket", mocap=True, pos=[*LAYOUT["basket_park"], 0])
    kw = dict(type=G.mjGEOM_BOX, friction=[bs["friction"], 0.005, 0.0001], solref=bs["solref"],
              priority=2, rgba=bs["rgba"])
    body.add_geom(name="basket_bottom", pos=[0, 0, t / 2], size=[W / 2 + t, W / 2 + t, t / 2], **kw)
    for i, (px, py, sx, sy) in enumerate([(W / 2 + t / 2, 0, t / 2, W / 2 + t),
                                          (-W / 2 - t / 2, 0, t / 2, W / 2 + t),
                                          (0, W / 2 + t / 2, W / 2, t / 2),
                                          (0, -W / 2 - t / 2, W / 2, t / 2)]):
        body.add_geom(name=f"basket_wall{i}", pos=[px, py, H / 2], size=[sx, sy, H / 2], **kw)

    # 목표 표시 (충돌 없음)
    body = wb.add_body(name="goal", mocap=True, pos=[0, 0, -1])
    body.add_geom(name="goal_mark", type=G.mjGEOM_CYLINDER, size=[0.03, 0.0008, 0], pos=[0, 0, 0.0008],
                  contype=0, conaffinity=0, rgba=[0.1, 0.75, 0.25, 0.55])

    for name, pos, tgt in [("overview", [1.30, -0.85, 0.75], [0.45, 0.0, 0.10]),
                           ("side", [1.75, 0.10, 0.30], [0.55, 0.10, 0.15]),
                           ("top", [0.5, 0.0, 2.0], [0.5, 0.0, 0.0])]:
        wb.add_camera(name=name, pos=pos, quat=lookat_quat(pos, tgt), fovy=45)

    model = spec.compile()
    info = {
        "block_half": half,
        "ball_radius": R,
        "pedestal_top": ph,
        "basket_inner": W, "basket_height": H, "basket_wall": t,
        "layout": LAYOUT,
    }
    return model, info
