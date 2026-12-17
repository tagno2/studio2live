"""2단계 공연장 음향 (형상): 파라메트릭 3D 원형 볼(bowl) 메시와 면별 재질, Eyring 잔향 계산과 지붕 흡음 보정.

몇 개의 치수(DEFAULT_ARENA)로 공연장 IR 계산(ism.py 이미지 소스·raytrace.py 레이트레이싱)이 쓸 삼각형 메시를 만든다.

좌표(방 기준, m): 원점 = 플로어 중앙 바닥, x = 무대 반대쪽(무대는 -x 끝), z = 위.
청취자가 무대(-x)를 바라보면 왼쪽이 -y다.
청취자(+x를 등지고 -x 무대를 보는 방향)는 원점 위 귀 높이에 있다.

공개된 KSPO돔 값은 지붕 경간 120 m, 정점 높이 29.4 m뿐이다(Structurae).
객석 단면·플로어 크기·처마 높이는 전형적인 아레나 단면을 가정한 값이며 `arena` JSON으로 덮어쓴다.

사용:
    python -m arena360.geometry --stl arena.stl --svg section.svg
"""
import argparse
import copy
import json

import numpy as np

# 9개 옥타브 대역 (63 Hz ~ 16 kHz). ism·raytrace·pa_array도 이 값을 쓴다
BANDS = np.array([63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000], float)
I500 = 3


def band_weights(f):
    """로그 주파수 레이즈드 코사인 크로스오버. 모든 대역 합이 정확히 1."""
    lf = np.log2(np.maximum(f, 1.0))
    lc = np.log2(BANDS)
    W = np.zeros((len(BANDS), f.size))
    for b in range(len(BANDS)):
        w = np.zeros_like(f)
        if b == 0:
            w[lf <= lc[0]] = 1
        else:
            m = (lf > lc[b - 1]) & (lf <= lc[b])
            w[m] = 0.5 - 0.5 * np.cos(np.pi * (lf[m] - lc[b - 1]) / (lc[b] - lc[b - 1]))
        if b == len(BANDS) - 1:
            w[lf > lc[b]] = 1
        else:
            m = (lf > lc[b]) & (lf <= lc[b + 1])
            w[m] = 0.5 + 0.5 * np.cos(np.pi * (lf[m] - lc[b]) / (lc[b + 1] - lc[b]))
        W[b] = w
    return W


# 공기 흡음 (dB/m, 20°C / 50%RH 근사).
AIR_DB_PER_M = [0.0001, 0.0004, 0.0011, 0.0019, 0.0037, 0.0097, 0.0328, 0.117, 0.30]

# 재질: 대역별 흡음률(alpha)과 산란 계수(scatter). 일반적인 흡음률 표 수준의 근사값.
# 지붕 면은 재질 이름 "roof"로 두고, 막(roof_membrane)과 흡음 라이너(roof_liner)를
# 라이너 비율 w로 섞는다: alpha = (1 - w)·막 + w·라이너. w는 calibrate_roof()가 정한다.
MATERIALS = {
    "audience_seated": {   # 관객이 앉은 객석 (만석)
        "alpha": [0.50, 0.60, 0.74, 0.88, 0.96, 0.93, 0.85, 0.80, 0.80],
        "scatter": [0.3, 0.4, 0.5, 0.6, 0.7, 0.7, 0.7, 0.7, 0.7]},
    "seats_empty": {       # 빈 객석 (쿠션 의자). 이 값일 때 공석 T30이 유사 아레나 실측(2.4~2.8 s)과 맞는다
        "alpha": [0.35, 0.49, 0.66, 0.80, 0.88, 0.82, 0.70, 0.65, 0.65],
        "scatter": [0.3, 0.4, 0.5, 0.6, 0.7, 0.7, 0.7, 0.7, 0.7]},
    "audience_floor": {    # 플로어 스탠딩 관객
        "alpha": [0.40, 0.50, 0.65, 0.80, 0.90, 0.92, 0.90, 0.85, 0.85],
        "scatter": [0.3, 0.4, 0.5, 0.6, 0.7, 0.7, 0.7, 0.7, 0.7]},
    "floor_empty": {       # 빈 플로어 (경기장 바닥 위 보호 덮개)
        "alpha": [0.10, 0.10, 0.08, 0.07, 0.06, 0.06, 0.06, 0.06, 0.06],
        "scatter": [0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]},
    "roof_membrane": {     # 막 지붕 (저역은 막 투과·진동으로 흡음, 중고역은 반사)
        "alpha": [0.35, 0.30, 0.15, 0.08, 0.05, 0.05, 0.05, 0.05, 0.05],
        "scatter": [0.1, 0.1, 0.15, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]},
    "roof_liner": {        # 유리섬유 흡음 라이너 + 단열층
        "alpha": [0.30, 0.50, 0.75, 0.90, 0.90, 0.85, 0.80, 0.75, 0.70],
        "scatter": [0.1, 0.1, 0.15, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]},
    "concrete": {          # 도장 콘크리트: 난간, 발코니 앞면, 콘코스
        "alpha": [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.03, 0.03],
        "scatter": [0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 0.15, 0.15, 0.15]},
    "glass": {
        "alpha": [0.25, 0.18, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02, 0.02],
        "scatter": [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]},
    "led_screen": {        # 무대 뒤 LED 스크린 (금속 프레임 + LED 모듈, 모듈 틈으로 약간 흡음)
        "alpha": [0.10, 0.08, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        "scatter": [0.05, 0.05, 0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3]},
    "drape": {             # 검은 커튼 (기본 형상에서는 안 쓰지만 설정으로 고를 수 있게 둔다)
        "alpha": [0.05, 0.07, 0.31, 0.49, 0.75, 0.70, 0.60, 0.55, 0.50],
        "scatter": [0.1, 0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]},
    "stage": {             # 무대 데크와 세트
        "alpha": [0.15, 0.15, 0.11, 0.10, 0.07, 0.06, 0.07, 0.07, 0.07],
        "scatter": [0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5]},
}

# 원형 볼 단면 (반지름 r, 높이 z). 공개값: 지름 120 m, 정점 29.4 m. 나머지는 가정.
DEFAULT_ARENA = {
    "name": "KSPO Dome class bowl (parametric, approx.)",
    "radius": 60.0,            # 외곽 벽 반지름 (공개값: 경간 120 m)
    "apex": 29.4,              # 지붕 정점 높이 (공개값)
    "eave": 23.0,              # 지붕 처마(외곽 링) 높이 (가정)
    # 아래 평면 치수는 KSPO돔 콘서트 좌석 배치도(2026 투어)를 외곽 지름 약 120 m로 축척해 잰 값.
    # 객석은 360도 대칭 (무대 뒤도 같은 단면).
    "floor_radius": 26.0,      # 플로어 반지름 (배치도: 1·15구역 안쪽 모서리 약 26 m)
    # 객석 단: [시작 반지름, 끝 반지름, 시작 높이, 끝 높이]. 첫 단 시작은 플로어 끝을 따른다.
    "tiers": [[26.0, 46.0, 1.2, 12.0], [47.0, 58.0, 13.5, 22.0]],
    "segments": 48,            # 원주 분할 수
    "roof_rings": 8,           # 지붕 동심원 분할 수
    # 무대 (엔드 스테이지, -x 끝): 무대 앞선 x보다 무대 쪽 플로어를 플로어 끝까지 채운 활꼴 데크.
    # 배치도: 무대 앞선은 중앙에서 약 17.5 m, 폭은 1·15구역에 거의 닿는다(앞선 폭 약 38 m).
    "stage": {"front_x": -17.5, "height": 1.8},
    # 무대 스크린: 무대 위, 바닥에 수직인 판. [앞면 x, 두께, 반폭, 꼭대기 높이] (꼭대기 ≈ 처마 23 m)
    "screen": [-23.0, 0.4, 11.0, 22.0],
    # 무대 뒤 ±이 각도 안 객석을 빈 객석으로 볼지 (0 = 다른 객석과 똑같이 관객)
    "stage_mask_deg": 0.0,
    "occupied": True,          # 만석이면 관객 재질, 아니면 빈 객석 재질
    "seat": [0.0, 0.0, 1.2],   # 청취 위치: 플로어 중앙 (확정 결정)
    # PA 라인어레이: 앞뒤는 무대 맨 앞, 좌우는 스탠딩 구역 끝(배치도: 중앙에서 약 ±20 m).
    # 좌표는 어레이 중심, 꼭대기 = z + 길이/2 = 22 m. 길이는 박스 12개 × 약 0.42 m (pa_array.py)
    "pa_left": [-17.5, -20.0, 19.5],     # 무대를 본 청취자의 왼쪽 = -y
    "pa_right": [-17.5, 20.0, 19.5],
    "pa_length": 5.0,
}


def load_arena(overrides=None):
    cfg = copy.deepcopy(DEFAULT_ARENA)
    if overrides:
        cfg.update(overrides)
    return cfg


# -- 메시 ---------------------------------------------------------------------
class Mesh:
    """삼각형 메시. 법선은 모두 공기(실내) 쪽을 향한다.

    vertices (V, 3), faces (F, 3) 정점 인덱스, material (F,) 재질 이름,
    obstacle (F,) bool: 무대 같은 내부 물체 면이면 True (외피 체적 계산에서 뺀다).
    """

    def __init__(self, vertices, faces, material, obstacle):
        self.vertices = np.asarray(vertices, float)
        self.faces = np.asarray(faces, int)
        self.material = np.asarray(material, object)
        self.obstacle = np.asarray(obstacle, bool)

    @property
    def tri(self):
        return self.vertices[self.faces]          # (F, 3, 3)

    @property
    def normals(self):
        t = self.tri
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    @property
    def areas(self):
        t = self.tri
        return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)

    @property
    def centroids(self):
        return self.tri.mean(axis=1)

    def volume(self):
        """공기 체적 (m³). 법선이 안쪽을 향하므로 발산 정리 부호를 뒤집는다."""
        t = self.tri
        signed = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
        return float(-np.sum(signed))

    def ray_hits(self, origin, direction, eps=1e-9):
        """반직선과 만나는 면의 (거리, 면 번호) 배열 (Möller–Trumbore, 모든 면 한 번에)."""
        t = self.tri
        e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        d = np.asarray(direction, float)
        pv = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pv)
        ok = np.abs(det) > eps
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = np.asarray(origin, float) - t[:, 0]
        u = np.einsum("ij,ij->i", tv, pv) * inv
        qv = np.cross(tv, e1)
        v = (qv @ d) * inv
        dist = np.einsum("ij,ij->i", e2, qv) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (dist > eps)
        idx = np.where(hit)[0]
        return dist[idx], idx

    def contains(self, p, direction=(0.3141, 0.2718, 0.9101)):
        """점이 공기 영역 안인지: 반직선이 외피·물체 면을 홀수 번 지나면 안쪽."""
        _, idx = self.ray_hits(p, np.asarray(direction) / np.linalg.norm(direction))
        return len(idx) % 2 == 1

    def area_by_material(self):
        out = {}
        for m, a in zip(self.material, self.areas):
            out[m] = out.get(m, 0.0) + float(a)
        return out

    def open_edges(self):
        """한 면에만 속하거나 3면 이상에 속한 모서리 수 (닫힌 메시면 0)."""
        e = np.sort(np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]],
                                    self.faces[:, [2, 0]]]), axis=1)
        _, counts = np.unique(e, axis=0, return_counts=True)
        return int(np.sum(counts != 2))

    def to_stl(self, path):
        with open(path, "w", encoding="ascii") as f:
            f.write("solid arena\n")
            for n, t in zip(self.normals, self.tri):
                f.write(f" facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n  outer loop\n")
                for v in t:
                    f.write(f"   vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}\n")
                f.write("  endloop\n endfacet\n")
            f.write("endsolid arena\n")


def floor_radius_at(cfg, phi):
    """방위 phi(라디안, +x = 0)에서 플로어 반지름.

    기본은 360도 대칭(어느 방위든 floor_radius). stage_floor_radius·stage_floor_deg를 설정하면
    무대 쪽(-x)만 넓힐 수 있다.
    """
    fr = cfg["floor_radius"]
    ext = cfg.get("stage_floor_radius", fr)
    a0, a1 = np.deg2rad(cfg.get("stage_floor_deg", [0.0, 0.0]))
    d = abs(np.angle(np.exp(1j * (phi - np.pi))))       # 무대 축에서 벌어진 각
    if d <= a0:
        w = 1.0
    elif d >= a1:
        w = 0.0
    else:
        w = 0.5 + 0.5 * np.cos(np.pi * (d - a0) / (a1 - a0))
    return fr + w * (ext - fr)


def profile(cfg, phi=0.0):
    """방위 phi의 외피 단면 꺾은선 [(r, z, 재질 종류)]. 각 구간의 재질은 시작점에 붙인다.

    재질 종류: floor, seat, concrete, roof. 실제 재질 이름은 build_mesh가 정한다.
    점 개수는 방위와 상관없이 같아서, 방위마다 단면을 바꿔도 메시가 닫힌다.
    """
    R, apex, eave = cfg["radius"], cfg["apex"], cfg["eave"]
    fr = floor_radius_at(cfg, phi)
    pts = [(0.0, 0.0, "floor"), (fr, 0.0, "concrete")]
    z = 0.0
    tiers = [list(t) for t in cfg["tiers"]]
    tiers[0][0] = fr
    for r0, r1, z0, z1 in tiers:
        if z0 > z:
            pts.append((r0, z0, "seat"))      # 난간·단 사이 수직면은 앞 점의 concrete
        else:
            pts[-1] = (pts[-1][0], pts[-1][1], "seat")
        pts.append((r1, z1, "concrete"))
        z = z1
    if pts[-1][0] < R:
        pts.append((R, z, "concrete"))        # 최상단 콘코스 바닥
    pts[-1] = (pts[-1][0], pts[-1][1], "concrete")
    pts.append((R, eave, "roof"))             # 외곽 벽 → 처마
    # 지붕: 구형 캡. 처마(R, eave)와 정점(0, apex)을 지나는 구의 반지름 Rc
    rise = apex - eave
    Rc = (R ** 2 + rise ** 2) / (2 * rise)
    n = cfg["roof_rings"]
    for k in range(1, n):
        r = R * (1 - k / n)
        pts.append((r, apex - Rc + np.sqrt(Rc ** 2 - r ** 2), "roof"))
    pts.append((0.0, apex, None))
    return pts


def _material_name(kind, cfg, behind_stage):
    occ = cfg["occupied"]
    if kind == "floor":
        return "audience_floor" if occ else "floor_empty"
    if kind == "seat":
        if behind_stage:
            return "seats_empty"     # 스크린 뒤 미판매 구역
        return "audience_seated" if occ else "seats_empty"
    if kind == "roof":
        return "roof"
    return "concrete"


def _prism(plan, z0, z1):
    """볼록 다각형 평면(K, 2, 반시계)을 z0~z1로 세운 기둥의 정점과 바깥을 향하는 삼각형."""
    plan = np.asarray(plan, float)
    K = len(plan)
    bv = np.vstack([np.c_[plan, np.full(K, z0)], np.c_[plan, np.full(K, z1)]])
    sf = []
    for k in range(1, K - 1):
        sf += [(0, k + 1, k), (K, K + k, K + k + 1)]           # 밑면, 윗면
    for k in range(K):
        a, b = k, (k + 1) % K
        sf += [(a, b, K + b), (a, K + b, K + a)]               # 옆면
    sf = np.array(sf)
    t = bv[sf]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    flip = np.einsum("ij,ij->i", n, t.mean(axis=1) - bv.mean(axis=0)) < 0
    sf[flip] = sf[flip][:, ::-1]
    return bv, sf


def obstacles(cfg):
    """내부 물체 목록 [{"plan": (K, 2) 반시계 볼록 다각형, "z0", "z1", "material"}].

    무대: 무대 앞선(front_x)보다 -x 쪽 플로어 전체를 채운 활꼴. 가장자리는 플로어 다각형(segments각형)
    바로 안쪽이라 객석 난간에 맞닿는다. 스크린: 무대 위에 선 얇은 직사각형 판.
    """
    out = []
    st = cfg.get("stage")
    if st:
        fx, h = st["front_x"], st["height"]
        r = cfg["floor_radius"] * np.cos(np.pi / cfg["segments"]) - 0.01
        th = np.arccos(-fx / r)
        arc = np.linspace(np.pi - th, np.pi + th, 25)          # 반시계: +y 앞 → 뒤 → -y 앞
        plan = np.c_[r * np.cos(arc), r * np.sin(arc)]
        out.append({"plan": plan, "z0": 0.0, "z1": h, "material": "stage"})
    sc = cfg.get("screen")
    if sc:
        x1, thick, hw, top = sc
        z0 = st["height"] if st else 0.0
        x0 = x1 - thick
        plan = np.array([[x1, -hw], [x1, hw], [x0, hw], [x0, -hw]])
        out.append({"plan": plan, "z0": z0, "z1": top, "material": "led_screen"})
    return out


def polygon_area(plan):
    x, y = np.asarray(plan, float).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def in_polygon(plan, x, y):
    """볼록 다각형(반시계) 안인지."""
    p = np.asarray(plan, float)
    q = np.roll(p, -1, axis=0)
    cross = (q[:, 0] - p[:, 0]) * (y - p[:, 1]) - (q[:, 1] - p[:, 1]) * (x - p[:, 0])
    return bool(np.all(cross >= -1e-9))


def box_mesh(L, W, H, material="wall"):
    """[0, L]×[0, W]×[0, H] 직육면체 방 (법선 안쪽). 해석해가 있는 상자에서 ism·raytrace를 검증하는 테스트용."""
    bv, sf = _prism([[0, 0], [L, 0], [L, W], [0, W]], 0.0, H)
    return Mesh(bv, sf[:, ::-1], [material] * len(sf), [False] * len(sf))


def build_mesh(cfg=None):
    """단면을 z축 둘레로 회전시켜 닫힌 외피 메시를 만들고, 무대 상자를 더한다."""
    cfg = cfg or load_arena()
    N = cfg["segments"]
    phis = 2 * np.pi * np.arange(N) / N
    prof = [profile(cfg, ph) for ph in phis]
    pts = prof[0]
    mask = np.deg2rad(cfg["stage_mask_deg"])

    verts, index = [], {}

    def vid(i, j):
        r, z, _ = prof[j % N][i]
        if r == 0.0:
            key = (i, 0)
        else:
            key = (i, j % N)
        if key not in index:
            index[key] = len(verts)
            phi = phis[key[1]]
            verts.append((r * np.cos(phi), r * np.sin(phi), z))  # 축 위 점은 phi와 무관
        return index[key]

    faces, mats, want = [], [], []
    for i in range(len(pts) - 1):
        kind = pts[i][2]
        for j in range(N):
            # 단면을 따라 걸을 때 공기는 항상 왼쪽: 2D 법선 (-dz, dr)
            pj = prof[j]
            dr, dz = pj[i + 1][0] - pj[i][0], pj[i + 1][1] - pj[i][1]
            a, b = vid(i, j), vid(i, j + 1)
            c, d = vid(i + 1, j + 1), vid(i + 1, j)
            # 무대 뒤 판정: 세그먼트 중심 방위가 -x 축에서 ±mask 이내
            phi_mid = phis[j] + np.pi / N
            behind = abs(np.angle(np.exp(1j * (phi_mid - np.pi)))) < mask
            m = _material_name(kind, cfg, behind)
            w = (-dz * np.cos(phi_mid), -dz * np.sin(phi_mid), dr)
            for tri in ((a, b, c), (a, c, d)):
                if len(set(tri)) == 3:
                    faces.append(tri)
                    mats.append(m)
                    want.append(w)
    verts = np.array(verts)
    faces = np.array(faces)
    # 법선이 공기 쪽(단면의 왼쪽)을 향하도록 정점 순서를 맞춘다
    t = verts[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    flip = np.einsum("ij,ij->i", n, np.array(want)) < 0
    faces[flip] = faces[flip][:, ::-1]
    obstacle = [False] * len(faces)

    # 무대 데크와 무대 뒤 스크린: 플로어 위에 놓인 닫힌 상자 (내부 물체)
    for ob in obstacles(cfg):
        bv, sf = _prism(ob["plan"], ob["z0"], ob["z1"])
        faces = np.vstack([faces, sf + len(verts)])
        verts = np.vstack([verts, bv])
        mats += [ob["material"]] * len(sf)
        obstacle += [True] * len(sf)
    return Mesh(verts, faces, mats, obstacle)


# -- 잔향 계산 -----------------------------------------------------------------
def band_alpha(name, liner=0.0, materials=MATERIALS):
    """재질의 대역별 흡음률. name == "roof"이면 라이너 비율 liner로 막과 섞는다."""
    if name == "roof":
        a = ((1 - liner) * np.array(materials["roof_membrane"]["alpha"], float)
             + liner * np.array(materials["roof_liner"]["alpha"], float))
    else:
        a = np.array(materials[name]["alpha"], float)
    return np.clip(a, 0.0, 0.99)


def eyring_rt60(mesh, liner=0.0, air_db_per_m=AIR_DB_PER_M, materials=MATERIALS):
    """대역별 Eyring RT60 (s). 4mV 공기 흡음 포함.

    주의: 흡음이 바닥(관객)과 천장에 몰린 공간에서는 Eyring이 잔향을 짧게 잡는 경향이 있다.
    최종 보정은 레이트레이싱 결과로 다시 한다(raytrace.calibration_trace).
    """
    V = mesh.volume()
    areas = mesh.area_by_material()
    S = sum(areas.values())
    A = sum(a * band_alpha(m, liner, materials) for m, a in areas.items())
    alpha_bar = np.clip(A / S, 1e-6, 0.99)
    m_air = np.asarray(air_db_per_m, float) / (10 * np.log10(np.e))   # dB/m → 1/m (에너지)
    return 0.161 * V / (-S * np.log(1 - alpha_bar) + 4 * m_air * V)


def calibrate_roof(mesh, rt60_500, lo=0.0, hi=1.0, **kw):
    """500 Hz Eyring RT60이 목표가 되는 지붕 라이너 비율(0~1)을 이분법으로 찾는다.

    반환 (비율, 대역별 RT60, 도달 여부). 범위 안에서 목표에 못 닿으면 가장 가까운 끝값.
    """
    f = lambda s: eyring_rt60(mesh, s, **kw)[I500]
    if f(lo) < rt60_500:
        return lo, eyring_rt60(mesh, lo, **kw), False
    if f(hi) > rt60_500:
        return hi, eyring_rt60(mesh, hi, **kw), False
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > rt60_500:
            lo = mid
        else:
            hi = mid
    s = 0.5 * (lo + hi)
    return s, eyring_rt60(mesh, s, **kw), True


def _interp_profile(seg, r):
    """r 위치의 높이. 수직 구간(같은 r)은 위쪽 값을 쓴다."""
    z = None
    for (r0, z0), (r1, z1) in zip(seg[:-1], seg[1:]):
        lo, hi = min(r0, r1), max(r0, r1)
        if lo <= r <= hi:
            zz = max(z0, z1) if hi == lo else z0 + (z1 - z0) * (r - r0) / (r1 - r0)
            z = zz if z is None else max(z, zz)
    return z


def is_inside(cfg, p):
    """점이 공기 영역 안에 있는지 (단면 기준 판정, 무대 상자 제외)."""
    x, y, z = p
    r = float(np.hypot(x, y))
    if r >= cfg["radius"]:
        return False
    pts = profile(cfg, float(np.arctan2(y, x)))
    k = next(i for i, q in enumerate(pts) if q[2] == "roof")   # 외곽 벽 시작 전까지가 바닥면
    floor_z = _interp_profile([(q[0], q[1]) for q in pts[:k]], r)
    roof_z = _interp_profile([(q[0], q[1]) for q in pts[k:]], r)
    for ob in obstacles(cfg):
        if ob["z0"] <= z <= ob["z1"] and in_polygon(ob["plan"], x, y):
            return False
    return floor_z < z < roof_z


def summary(cfg=None, rt60_500=2.0):
    """형상 요약 dict: 체적, 재질별 면적, 추정 수용 인원, 보정 전·후 RT60."""
    cfg = cfg or load_arena()
    mesh = build_mesh(cfg)
    areas = mesh.area_by_material()
    # 수용 인원 추정: 객석 수평 투영 0.5 m²/석, 스탠딩 플로어 2명/m²
    M = 720
    dphi = 2 * np.pi / M
    seat_plan = floor_plan = 0.0
    for ph in (np.arange(M) + 0.5) * dphi:
        fr = floor_radius_at(cfg, ph)
        floor_plan += 0.5 * fr ** 2 * dphi
        if abs(np.angle(np.exp(1j * (ph - np.pi)))) < np.deg2rad(cfg["stage_mask_deg"]):
            continue                      # 무대 뒤 미판매 구역
        r0s = [fr] + [t[0] for t in cfg["tiers"][1:]]
        seat_plan += sum(0.5 * (t[1] ** 2 - r0 ** 2) * dphi for t, r0 in zip(cfg["tiers"], r0s))
    for ob in obstacles(cfg):
        if ob["z0"] == 0.0:
            floor_plan -= polygon_area(ob["plan"])
    liner, rt, ok = calibrate_roof(mesh, rt60_500)
    empty = load_arena({**cfg, "occupied": False})
    rt_empty = eyring_rt60(build_mesh(empty), liner)
    return {
        "name": cfg["name"],
        "faces": int(len(mesh.faces)),
        "open_edges": mesh.open_edges(),
        "volume_m3": mesh.volume(),
        "surface_m2": float(sum(areas.values())),
        "area_by_material_m2": {k: round(v, 1) for k, v in sorted(areas.items())},
        "seats_est": int(seat_plan / 0.5),
        "standing_est": int(floor_plan * 2),
        "rt60_full_liner": [round(float(x), 2) for x in eyring_rt60(mesh, 1.0)],
        "rt60_bare_membrane": [round(float(x), 2) for x in eyring_rt60(mesh, 0.0)],
        "roof_liner_fraction": round(float(liner), 3),
        "roof_alpha_500": round(float(band_alpha("roof", liner)[I500]), 3),
        "calibrated": bool(ok),
        "rt60_occupied": [round(float(x), 2) for x in rt],
        "rt60_empty": [round(float(x), 2) for x in rt_empty],
        "t30_empty_125_2k_mean": round(float(np.mean(rt_empty[1:6])), 2),
        "bass_ratio_125_500": round(float(rt[1] / rt[I500]), 2),
    }


def section_svg(cfg, path, scale=8.0):
    """y=0 평면 단면(양쪽)을 SVG로 그린다. 무대·PA·청취 위치 표시."""
    pts = profile(cfg)
    R, H = cfg["radius"], cfg["apex"]
    W, Ht = (2 * R + 10) * scale, (H + 8) * scale

    def xy(x, z):
        return (x + R + 5) * scale, Ht - (z + 4) * scale

    colors = {"floor": "#c48", "seat": "#c48", "concrete": "#777", "roof": "#38c"}
    lines = []
    for side in (1, -1):
        pts = profile(cfg, 0.0 if side == 1 else np.pi)
        for i in range(len(pts) - 1):
            (r0, z0, k), (r1, z1, _) = pts[i], pts[i + 1]
            if side == -1 and k == "seat" and cfg["stage_mask_deg"] > 0:
                col = "#bbb"   # 무대 뒤(-x) 객석을 빈 객석으로 설정한 경우
            else:
                col = colors.get(k, "#777")
            x0, y0 = xy(side * r0, z0)
            x1, y1 = xy(side * r1, z1)
            lines.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                         f'stroke="{col}" stroke-width="3"/>')
    for ob in obstacles(cfg):
        col = "#a86" if ob["material"] == "stage" else "#111"
        a, b = xy(ob["plan"][:, 0].min(), ob["z1"])
        c, d = xy(ob["plan"][:, 0].max(), ob["z0"])
        lines.append(f'<rect x="{a:.1f}" y="{b:.1f}" width="{max(c - a, 3):.1f}" height="{d - b:.1f}" '
                     f'fill="{col}"/>')
    for key, col in (("pa_left", "#e60"), ("seat", "#080")):
        p = cfg[key]
        cx, cy = xy(p[0], p[2])
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}"/>')
    legend = ("파랑 지붕 · 분홍 관객 · 회색 콘크리트 · "
              "갈색 무대 · 검정 무대 스크린 · 주황 PA · 초록 청취 위치")
    lines.append(f'<text x="10" y="20" font-size="16" font-family="sans-serif">{legend}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{Ht:.0f}">'
           f'<rect width="100%" height="100%" fill="white"/>' + "".join(lines) + "</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def plan_svg(cfg, path, scale=6.0):
    """평면도 SVG: 플로어 경계, 객석 단, 무대 뒤 미판매 구역, 무대·스크린·PA·청취 위치. 위쪽이 무대."""
    R = cfg["radius"]
    W = (2 * R + 10) * scale

    def xy(x, y):          # 무대(-x)를 위로, 청취자의 왼쪽(-y)을 화면 왼쪽으로
        return (y + R + 5) * scale, (x + R + 5) * scale

    phis = np.linspace(0, 2 * np.pi, 361)

    def ring(radii, col, width=2):
        pts = " ".join("%.1f,%.1f" % xy(r * np.cos(p), r * np.sin(p)) for r, p in zip(radii, phis))
        return f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{width}"/>'

    out = [ring([floor_radius_at(cfg, p) for p in phis], "#c48", 3)]
    for t in cfg["tiers"][1:]:
        out.append(ring([t[0]] * len(phis), "#777"))
    out.append(ring([cfg["tiers"][-1][1]] * len(phis), "#777"))
    out.append(ring([R] * len(phis), "#38c", 3))
    m = np.deg2rad(cfg["stage_mask_deg"])
    for a in ((np.pi - m, np.pi + m) if m > 0 else ()):
        x0, y0 = xy(floor_radius_at(cfg, a) * np.cos(a), floor_radius_at(cfg, a) * np.sin(a))
        x1, y1 = xy(R * np.cos(a), R * np.sin(a))
        out.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                   f'stroke="#bbb" stroke-width="2" stroke-dasharray="6 4"/>')
    for ob in obstacles(cfg):
        col = "#a86" if ob["material"] == "stage" else "#111"
        pts = " ".join("%.1f,%.1f" % xy(x, y) for x, y in ob["plan"])
        out.append(f'<polygon points="{pts}" fill="{col}" stroke="{col}" stroke-width="2"/>')
    for key, col in (("pa_left", "#e60"), ("pa_right", "#e60"), ("seat", "#080")):
        cx, cy = xy(cfg[key][0], cfg[key][1])
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}"/>')
    legend = "분홍 플로어 경계 · 회색 객석 단 · 파랑 외곽 벽 · 갈색 무대 · 검정 스크린 · 주황 PA · 초록 청취 위치"
    out.append(f'<text x="10" y="{W + 22:.0f}" font-size="14" font-family="sans-serif">{legend}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{W + 34:.0f}">'
           f'<rect width="100%" height="100%" fill="white"/>' + "".join(out) + "</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="arena360.geometry",
                                 description="원형 볼 아레나 메시 생성, 체적·면적·Eyring 잔향 요약")
    ap.add_argument("--arena", help="형상 설정 JSON (DEFAULT_ARENA 키 덮어쓰기)")
    ap.add_argument("--rt60", type=float, default=2.0, help="500 Hz 만석 RT60 목표 (s, 기본 2.0)")
    ap.add_argument("--stl", help="메시를 STL로 저장")
    ap.add_argument("--svg", help="단면 그림을 SVG로 저장")
    ap.add_argument("--plan", help="평면도를 SVG로 저장")
    a = ap.parse_args(argv)
    cfg = load_arena(json.load(open(a.arena, encoding="utf-8")) if a.arena else None)
    s = summary(cfg, a.rt60)
    print(json.dumps(s, ensure_ascii=False, indent=2))
    if a.stl:
        build_mesh(cfg).to_stl(a.stl)
        print(f"[STL] {a.stl}")
    if a.svg:
        section_svg(cfg, a.svg)
        print(f"[SVG] {a.svg}")
    if a.plan:
        plan_svg(cfg, a.plan)
        print(f"[평면] {a.plan}")


if __name__ == "__main__":
    main()
