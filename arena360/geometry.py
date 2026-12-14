"""3D 아레나 형상: 원형 볼(bowl) 메시와 면별 재질, Eyring 잔향 계산과 지붕 흡음 보정.

B안 1단계. 공연장 IR 계산(이미지 소스·레이트레이싱)이 쓸 삼각형 메시를 만든다.
아직 렌더링 경로(`venue.py`)에는 연결하지 않는다.

좌표(방 기준, m): 원점 = 플로어 중앙 바닥, x = 무대 반대쪽(무대는 -x 끝), y = 왼쪽, z = 위.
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

# venue.BANDS와 같은 9개 옥타브 대역 (63 Hz ~ 16 kHz)
BANDS = np.array([63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000], float)
I500 = 3

# 공기 흡음 (dB/m, 20°C / 50%RH 근사). venue.DEFAULT_VENUE와 같은 값.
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
    "floor_radius": 30.0,      # 플로어 반지름 (가정)
    "barrier": 1.2,            # 플로어와 1층 사이 난간 높이
    # 객석 단: [시작 반지름, 끝 반지름, 시작 높이, 끝 높이] (가정, 경사 약 30~40°)
    "tiers": [[30.0, 47.0, 1.2, 12.0], [47.0, 58.0, 13.5, 22.0]],
    "segments": 48,            # 원주 분할 수
    "roof_rings": 8,           # 지붕 동심원 분할 수
    # 무대 (엔드 스테이지, -x 끝): 데크 [x0, x1, 반폭 y, 높이]
    "stage": [-27.0, -15.0, 8.0, 1.8],
    # 무대 뒤 스크린: 바닥에 수직으로 선 판 [뒷면 x, 앞면 x, 반폭 y, 높이] (가정)
    "screen": [-27.4, -27.0, 12.0, 14.0],
    "stage_mask_deg": 55.0,    # 무대 뒤 ±이 각도 안의 객석은 판매하지 않음 → 빈 객석 재질
    "occupied": True,          # 만석이면 관객 재질, 아니면 빈 객석 재질
    "seat": [0.0, 0.0, 1.2],   # 청취 위치: 플로어 중앙 (확정 결정)
    "pa_left": [-17.0, 13.0, 14.0],
    "pa_right": [-17.0, -13.0, 14.0],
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


def profile(cfg):
    """외피 단면 꺾은선 [(r, z, 재질 종류)]. 각 구간의 재질은 시작점에 붙인다.

    재질 종류: floor, seat, concrete, roof. 실제 재질 이름은 build_mesh가 정한다.
    """
    R, apex, eave = cfg["radius"], cfg["apex"], cfg["eave"]
    pts = [(0.0, 0.0, "floor"), (cfg["floor_radius"], 0.0, "concrete")]
    z = 0.0
    for r0, r1, z0, z1 in cfg["tiers"]:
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


def _box(x0, x1, y0, y1, z0, z1):
    """축 정렬 상자의 정점 (8, 3)과 바깥(공기 쪽)을 향하는 삼각형 (12, 3)."""
    bv = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)])
    # 정점 순서: idx = 4*z + 2*y + x
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    sf = np.array([t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    t = bv[sf]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    flip = np.einsum("ij,ij->i", n, t.mean(axis=1) - bv.mean(axis=0)) < 0
    sf[flip] = sf[flip][:, ::-1]
    return bv, sf


def obstacles(cfg):
    """내부 물체 상자 목록 [(x0, x1, y0, y1, z0, z1)]: 무대 데크, 무대 뒤 스크린."""
    out = []
    for key in ("stage", "screen"):
        if cfg.get(key):
            x0, x1, hw, h = cfg[key]
            out.append((x0, x1, -hw, hw, 0.0, h))
    return out


def build_mesh(cfg=None):
    """단면을 z축 둘레로 회전시켜 닫힌 외피 메시를 만들고, 무대 상자를 더한다."""
    cfg = cfg or load_arena()
    pts = profile(cfg)
    N = cfg["segments"]
    phis = 2 * np.pi * np.arange(N) / N
    mask = np.deg2rad(cfg["stage_mask_deg"])

    verts, index = [], {}

    def vid(i, j):
        r, z, _ = pts[i]
        if r == 0.0:
            key = (i, 0)
        else:
            key = (i, j % N)
        if key not in index:
            index[key] = len(verts)
            phi = phis[key[1]]
            verts.append((r * np.cos(phi), r * np.sin(phi), z))
        return index[key]

    faces, mats, want = [], [], []
    for i in range(len(pts) - 1):
        kind = pts[i][2]
        # 단면을 따라 걸을 때 공기는 항상 왼쪽: 2D 법선 (-dz, dr)
        dr, dz = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
        for j in range(N):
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
    names = [k for k in ("stage", "screen") if cfg.get(k)]
    for bounds, key in zip(obstacles(cfg), names):
        name = "stage" if key == "stage" else "led_screen"
        bv, sf = _box(*bounds)
        faces = np.vstack([faces, sf + len(verts)])
        verts = np.vstack([verts, bv])
        mats += [name] * len(sf)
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
    최종 보정은 레이트레이싱 결과로 다시 한다(3주차).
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
    pts = profile(cfg)
    k = next(i for i, q in enumerate(pts) if q[2] == "roof")   # 외곽 벽 시작 전까지가 바닥면
    floor_z = _interp_profile([(q[0], q[1]) for q in pts[:k]], r)
    roof_z = _interp_profile([(q[0], q[1]) for q in pts[k:]], r)
    for x0, x1, y0, y1, z0, z1 in obstacles(cfg):
        if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1:
            return False
    return floor_z < z < roof_z


def summary(cfg=None, rt60_500=2.3):
    """형상 요약 dict: 체적, 재질별 면적, 추정 수용 인원, 보정 전·후 RT60."""
    cfg = cfg or load_arena()
    mesh = build_mesh(cfg)
    areas = mesh.area_by_material()
    # 수용 인원 추정: 객석 수평 투영 0.5 m²/석, 스탠딩 플로어 2명/m²
    seat_plan = 0.0
    for r0, r1, _, _ in cfg["tiers"]:
        seat_plan += np.pi * (r1 ** 2 - r0 ** 2)
    seat_plan *= 1 - cfg["stage_mask_deg"] / 180.0
    floor_plan = np.pi * cfg["floor_radius"] ** 2
    for x0, x1, y0, y1, _, _ in obstacles(cfg):
        floor_plan -= (x1 - x0) * (y1 - y0)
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
        for i in range(len(pts) - 1):
            (r0, z0, k), (r1, z1, _) = pts[i], pts[i + 1]
            if side == -1 and k == "seat":
                col = "#bbb"   # 무대 뒤(-x) 객석은 미판매 빈 객석
            else:
                col = colors.get(k, "#777")
            x0, y0 = xy(side * r0, z0)
            x1, y1 = xy(side * r1, z1)
            lines.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                         f'stroke="{col}" stroke-width="3"/>')
    for (x0, x1, _, _, z0, z1), col in zip(obstacles(cfg), ("#a86", "#111")):
        a, b = xy(x0, z1)
        c, d = xy(x1, z0)
        lines.append(f'<rect x="{a:.1f}" y="{b:.1f}" width="{max(c - a, 3):.1f}" height="{d - b:.1f}" '
                     f'fill="{col}"/>')
    for key, col in (("pa_left", "#e60"), ("seat", "#080")):
        p = cfg[key]
        cx, cy = xy(p[0], p[2])
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}"/>')
    legend = ("파랑 지붕 · 분홍 관객 · 연회색 빈 객석 · 회색 콘크리트 · "
              "갈색 무대 · 검정 무대 스크린 · 주황 PA · 초록 청취 위치")
    lines.append(f'<text x="10" y="20" font-size="16" font-family="sans-serif">{legend}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{Ht:.0f}">'
           f'<rect width="100%" height="100%" fill="white"/>' + "".join(lines) + "</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="arena360.geometry",
                                 description="원형 볼 아레나 메시 생성, 체적·면적·Eyring 잔향 요약")
    ap.add_argument("--arena", help="형상 설정 JSON (DEFAULT_ARENA 키 덮어쓰기)")
    ap.add_argument("--rt60", type=float, default=2.3, help="500 Hz 만석 RT60 목표 (s, 기본 2.3)")
    ap.add_argument("--stl", help="메시를 STL로 저장")
    ap.add_argument("--svg", help="단면 그림을 SVG로 저장")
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


if __name__ == "__main__":
    main()
