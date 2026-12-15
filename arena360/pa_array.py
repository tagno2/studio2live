"""B안 4주차: 대형 아레나에서 흔한 PA 배치와 대역별 지향 패턴.

2026-12-15 사용자 결정: 스피커 기종·서브 배치는 대형 아레나에서 흔한 배치로 가정한다.
  * 메인: 좌우 각 12박스 J자 라인어레이. 꼭대기는 처마 높이 근처(설정 pa_left/right의 중심 z
    + pa_length/2), 플로어 반대편 끝(+x 스탠딩 끝)을 향해 수평 조준, 위쪽 박스는 먼 객석, 아래쪽
    박스는 무대 앞 플로어를 겨누도록 박스 사이 각(스플레이)이 아래로 갈수록 커진다.
  * 서브: 메인 바깥쪽에 매단 8박스 서브 어레이 좌우 + 무대 앞 바닥 서브 12개 한 줄.
    서브는 모노(L+R)/2로 받고 80 Hz 크로스오버. 서브는 카디오이드(뒤쪽 약 -15 dB)로 가정.
  * 시스템 튜닝 가정: 각 음원 묶음은 청취 좌석(중앙 1석) 방향 직접음이 대역별로 평탄하도록
    맞춰져 있고(지향 이득을 좌석 방향 = 1로 정규화), 서브는 좌석에서 메인 직접음과 같은 시각에
    도착하도록 지연 정렬된다.

한 묶음(라인어레이 한 줄, 바닥 서브 한 줄)은 음향 중심의 점음원 하나로 보고, 방향별 세기만
박스 위치·각도로 계산한 원거리 지향 패턴을 쓴다. 패턴은 대역 안 8개 주파수에서 박스들을
위상까지 더한 세기의 평균이라, 저역에서는 어레이 길이에 따른 수직 지향이, 고역에서는 박스별
지향과 스플레이가 반영된다.

좌표는 geometry.py와 같은 방 좌표 (무대 = -x, 무대를 본 청취자의 왼쪽 = -y, 위 = +z).
"""
import numpy as np

from . import geometry as geo
from .dsp import C_SOUND

BANDS = geo.BANDS
N_AZ, N_EL = 180, 91            # 지향 격자: 방위 2°, 고각 2°

# 박스 하나의 대역별 -6 dB 빔폭 (도). 흔한 대형 라인어레이 박스 공개 사양 수준의 가정값
MAIN_BOX = {
    "bw_h": [330, 300, 220, 140, 110, 100, 95, 90, 85],
    "bw_v": [330, 300, 200, 110, 60, 30, 15, 10, 8],
    "floor_db": -25.0,
}
# 위에서부터 박스별 하향 각 (도, 수평 아래가 +). 아래로 갈수록 스플레이가 커지는 J자
MAIN_TILTS = [-1.0, 0.0, 1.0, 2.0, 3.5, 5.0, 7.0, 10.0, 14.0, 19.0, 26.0, 35.0]
SUB_REAR_DB = -15.0             # 카디오이드 서브 뒤쪽 감쇠
CROSSOVER_HZ = 80.0
ARC_RADIUS = 16.0               # 바닥 서브 전기 아크 지연의 가상 반경 (m)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def grid_dirs():
    """지향 격자 방향 (N_AZ, N_EL, 3) 방 좌표 단위벡터. 방위 = atan2(y, x)."""
    az = -np.pi + np.arange(N_AZ) * (2 * np.pi / N_AZ)
    el = np.linspace(-np.pi / 2, np.pi / 2, N_EL)
    A, E = np.meshgrid(az, el, indexing="ij")
    return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1)


def grid_index(d):
    """방향 (..., 3) → 격자 번호 (ia, ie). raytrace 커널과 같은 규칙."""
    d = _unit(d)
    az = np.arctan2(d[..., 1], d[..., 0])
    el = np.arcsin(np.clip(d[..., 2], -1, 1))
    ia = np.round((az + np.pi) / (2 * np.pi / N_AZ)).astype(int) % N_AZ
    ie = np.clip(np.round((el + np.pi / 2) / (np.pi / (N_EL - 1))).astype(int), 0, N_EL - 1)
    return ia, ie


def _beam_db(theta_deg, bw, floor_db):
    """축에서 theta만큼 벗어난 방향의 감쇠 (dB). 빔폭 절반에서 -6 dB인 포물선, 바닥 floor_db."""
    return np.maximum(-6.0 * (theta_deg / (0.5 * bw)) ** 2, floor_db)


class Group:
    """음원 묶음 하나: 박스 위치·조준과 대역별 지향 격자.

    name, center (3,), boxes (K, 3) 방 좌표, aims (K, 3) 박스 축, kind "main" | "sub",
    feed "L" | "R" | "mono".
    """

    def __init__(self, name, boxes, aims, kind, feed, lateral, delays=None):
        self.name = name
        self.boxes = np.asarray(boxes, float)
        self.aims = _unit(aims)
        self.center = self.boxes.mean(axis=0)
        self.kind = kind
        self.feed = feed
        self.lateral = _unit(lateral)                 # 박스의 가로축 (수평)
        self.delays = np.zeros(len(self.boxes)) if delays is None else np.asarray(delays, float)
        self.power = self._pattern(grid_dirs())       # (대역, N_AZ, N_EL) 원거리 세기
        self.gain = None                              # 좌석 기준 정규화 후 진폭 격자

    # -- 패턴 --------------------------------------------------------------------
    def _element_amp(self, u, b):
        """박스별 진폭 (K, ...) — u (..., 3) 방향."""
        out = []
        for a in self.aims:
            if self.kind == "sub":
                c = np.einsum("...j,j->...", u, _unit([a[0], a[1], 0.0]))
                rear = 10 ** (SUB_REAR_DB / 20)
                out.append(rear + (1 - rear) * 0.5 * (1 + c))      # 카디오이드
                continue
            up = np.cross(self.lateral, a)                         # 박스 위쪽 축
            fx = np.einsum("...j,j->...", u, a)
            fy = np.einsum("...j,j->...", u, self.lateral)
            fz = np.einsum("...j,j->...", u, up)
            th_h = np.degrees(np.abs(np.arctan2(fy, fx)))
            th_v = np.degrees(np.abs(np.arcsin(np.clip(fz, -1, 1))))
            db = (_beam_db(th_h, MAIN_BOX["bw_h"][b], MAIN_BOX["floor_db"])
                  + _beam_db(th_v, MAIN_BOX["bw_v"][b], MAIN_BOX["floor_db"]))
            out.append(10 ** (np.maximum(db, MAIN_BOX["floor_db"]) / 20))
        return np.array(out)

    def _pattern(self, u):
        rel = self.boxes - self.center
        path = np.einsum("...j,kj->k...", u, rel)                  # (K, ...) 경로 차
        P = np.zeros((len(BANDS),) + u.shape[:-1])
        for b, fc in enumerate(BANDS):
            amp = self._element_amp(u, b)
            for f in fc * 2 ** np.linspace(-0.5, 0.5, 8):
                # 방향 u로 앞서 있는 박스일수록 먼저 도착, 박스별 전기 지연은 늦춘다
                tau = self.delays.reshape((-1,) + (1,) * (path.ndim - 1))
                ph = np.exp(2j * np.pi * f * (path / C_SOUND - tau))
                P[b] += np.abs(np.sum(amp * ph, axis=0)) ** 2
            P[b] /= 8 * len(self.boxes) ** 2
        return P

    def normalize(self, seat, floor_db=-15.0):
        """좌석 방향 세기가 1이 되도록 진폭 격자를 만든다 (시스템 튜닝 가정).

        좌석이 간섭 골에 걸린 대역은 최대값 대비 floor_db를 하한으로 둬 과보정을 막는다.
        """
        ia, ie = grid_index(np.asarray(seat, float) - self.center)
        ref = self.power[:, ia, ie]
        ref = np.maximum(ref, self.power.reshape(len(BANDS), -1).max(axis=1) * 10 ** (floor_db / 10))
        self.gain = np.sqrt(self.power / ref[:, None, None])
        return self

    def amp(self, d):
        """방향 (n, 3) → 대역별 진폭 (n, 대역)."""
        ia, ie = grid_index(d)
        return self.gain[:, ia, ie].T

    def directivity_index(self, b):
        """대역 b의 좌석 기준 지향 계수 Q = 1 / (구면 평균 세기). 1/Q 근사와 비교용."""
        el = np.linspace(-np.pi / 2, np.pi / 2, N_EL)
        w = np.cos(el)[None, :] * np.ones((N_AZ, 1))
        return 1.0 / float(np.sum(self.gain[b] ** 2 * w) / np.sum(w))


def _line_array(top, aim_h, tilts, box_h):
    """J자 라인어레이 박스 중심·축. top: 맨 위 박스 윗면 앞 모서리 근처 (3,)."""
    aim_h = _unit([aim_h[0], aim_h[1], 0.0])
    boxes, aims = [], []
    p = np.asarray(top, float)
    for t in np.radians(tilts):
        a = np.cos(t) * aim_h + np.array([0, 0, -np.sin(t)])
        down = -np.sin(t) * aim_h + np.array([0, 0, -np.cos(t)])     # 축에 수직, 아래쪽
        boxes.append(p + 0.5 * box_h * down)
        aims.append(a)
        p = p + box_h * down
    return np.array(boxes), np.array(aims)


def build_system(cfg=None):
    """흔한 아레나 PA 배치 → Group 목록 (메인 L, 메인 R, 매단 서브 L, R, 바닥 서브)."""
    cfg = cfg or geo.load_arena()
    seat = np.asarray(cfg["seat"], float)
    L = float(cfg["pa_length"])
    target = np.array([cfg["floor_radius"], 0.0])                      # 반대편 스탠딩 끝
    groups = []
    for key, feed in (("pa_left", "L"), ("pa_right", "R")):
        c = np.asarray(cfg[key], float)
        aim = target - c[:2]
        boxes, aims = _line_array([c[0], c[1], c[2] + L / 2], aim, MAIN_TILTS, L / len(MAIN_TILTS))
        boxes += c - boxes.mean(axis=0)                                # 음향 중심 = 설정 위치
        lat = np.cross([0, 0, 1.0], _unit([aim[0], aim[1], 0.0]))
        groups.append(Group(f"main_{feed}", boxes, aims, "main", feed, lat))
    # 매단 서브: 메인 바깥쪽 3 m, 8박스 × 0.75 m, 꼭대기는 메인과 같은 높이, 정면(+x) 조준
    for key, feed in (("pa_left", "L"), ("pa_right", "R")):
        c = np.asarray(cfg[key], float)
        y = c[1] + 3.0 * np.sign(c[1])
        top = c[2] + L / 2
        boxes = np.array([[c[0], y, top - 0.375 - 0.75 * k] for k in range(8)])
        aims = np.tile([1.0, 0.0, 0.0], (8, 1))
        groups.append(Group(f"flown_sub_{feed}", boxes, aims, "sub", "mono", [0, 1.0, 0]))
    # 바닥 서브: 무대 앞선 바로 앞 1 m, 메인 사이 폭에 12개 한 줄. 흔히 쓰는 대로 전기 아크 지연
    # (뒤쪽 ARC_RADIUS m의 가상 점음원처럼 파면을 휘게)으로 가운데 몰림(파워 앨리)을 줄인다
    st = cfg["stage"]
    span = abs(float(cfg["pa_left"][1])) - 2.0
    ys = np.linspace(-span, span, 12)
    boxes = np.c_[np.full(12, st["front_x"] + 1.0), ys, np.full(12, 0.6)]
    aims = np.tile([1.0, 0.0, 0.0], (12, 1))
    arc = (np.hypot(ARC_RADIUS, ys) - ARC_RADIUS) / C_SOUND
    groups.append(Group("ground_sub", boxes, aims, "sub", "mono", [0, 1.0, 0], delays=arc))
    for g in groups:
        g.normalize(seat)
    return groups


def crossover(f, kind, fc=CROSSOVER_HZ):
    """영위상 진폭 상보 크로스오버 (메인 + 서브 = 1). kind "main" = 고역, "sub" = 저역."""
    lp = 1.0 / (1.0 + (np.asarray(f, float) / fc) ** 4)
    return lp if kind == "sub" else 1.0 - lp


def summary(cfg=None):
    """배치·지향 요약 (좌석 방향 기준 Q 포함)."""
    cfg = cfg or geo.load_arena()
    seat = np.asarray(cfg["seat"], float)
    out = []
    for g in build_system(cfg):
        d = seat - g.center
        out.append({
            "name": g.name, "feed": g.feed, "boxes": len(g.boxes),
            "center": [round(float(x), 2) for x in g.center],
            "top_z": round(float(g.boxes[:, 2].max()), 2),
            "bottom_z": round(float(g.boxes[:, 2].min()), 2),
            "seat_distance_m": round(float(np.linalg.norm(d)), 1),
            "q_re_seat": [round(g.directivity_index(b), 1) for b in range(len(BANDS))],
        })
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), ensure_ascii=False, indent=2))
