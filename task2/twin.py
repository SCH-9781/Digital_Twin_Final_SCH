"""트윈 물성 설정. 팀원마다 twins/<이름>.json 하나. 빠진 항목은 DEFAULT 값을 쓴다."""
import copy
import json
from pathlib import Path

TWIN_DIR = Path(__file__).resolve().parent / "twins"

DEFAULT = {
    "name": "default",
    "timestep": 0.002,      # Task 1 보정 때와 같은 값이어야 한다 (README 3절 (b))
    "cone": "elliptic",
    "floor": {"rgb": [0.62, 0.50, 0.36]},
    "block": {
        "size": [0.05, 0.05, 0.05],     # 가로, 세로, 높이 [m]
        "mass": 0.10,
        "friction": 0.35,               # 블록-바닥 미끄럼 마찰 (블록 geom 우선순위가 높아 이 값이 쓰인다)
        "solref": [0.02, 1.0],
        "rgba": [0.85, 0.35, 0.15, 1],
    },
    "ball": {
        "radius": 0.033,
        "mass": 0.057,
        "hollow": True,                 # True: I = 2/3 m R^2 (속 빈 공), False: 2/5 m R^2
        "friction": 0.6,
        "solref": [-20000, -26],        # 음수 = (강성, 감쇠) 직접 지정, 반발계수 약 0.75
        "rgba": [0.80, 0.90, 0.15, 1],
    },
    "basket": {
        "inner": 0.16,                  # 안쪽 한 변 [m]. 22 cm 에서는 보정 전 플래너도 100% 라 변별력이 없었다
        "height": 0.06,                 # 벽 높이
        "wall": 0.006,
        "friction": 1.0,
        "solref": [0.02, 1.0],          # 천을 깐 바구니: 임계 감쇠라 안에서 다시 튀어 나가지 않는다
        "rgba": [0.35, 0.25, 0.60, 1],
    },
}


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_twin(name_or_path):
    """'placeholder' 처럼 이름만 주면 twins/placeholder.json 을 읽는다."""
    p = Path(name_or_path)
    if not p.suffix:
        p = TWIN_DIR / f"{name_or_path}.json"
    over = json.loads(p.read_text(encoding="utf-8"))
    over = {k: v for k, v in over.items() if not k.startswith("_")}
    return _merge(copy.deepcopy(DEFAULT), over)
