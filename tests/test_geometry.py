import numpy as np
import pytest

from arena360 import geometry as g


@pytest.fixture(scope="module")
def cfg():
    return g.load_arena()


@pytest.fixture(scope="module")
def mesh(cfg):
    return g.build_mesh(cfg)


def test_mesh_is_closed(mesh):
    # 외피와 무대 상자 모두 닫혀 있어야 체적·레이트레이싱이 성립한다
    assert mesh.open_edges() == 0


def test_normals_point_into_air(cfg, mesh):
    # 각 면 중심에서 법선 방향으로 조금 나간 점은 공기 영역 안이어야 한다
    n, c = mesh.normals, mesh.centroids
    hidden = np.zeros(len(c), bool)       # 무대·스크린 밑에 깔린 플로어 면
    for x0, x1, y0, y1, _, _ in g.obstacles(cfg):
        hidden |= ((c[:, 2] < 1e-6) & (c[:, 0] >= x0) & (c[:, 0] <= x1)
                   & (c[:, 1] >= y0) & (c[:, 1] <= y1))
    bottom = mesh.obstacle & (n[:, 2] < -0.9)          # 플로어에 닿은 상자 밑면은 제외
    for i in np.where(~bottom & ~hidden)[0]:
        p = c[i] + 0.05 * n[i]
        if mesh.obstacle[i] and any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and z0 <= p[2] <= z1
                                    for x0, x1, y0, y1, z0, z1 in g.obstacles(cfg)):
            continue                                   # 무대 뒷면처럼 스크린에 맞붙은 면
        assert g.is_inside(cfg, p), (i, mesh.material[i], c[i])


def test_volume_matches_revolved_profile(cfg, mesh):
    # 단면을 회전시킨 해석 체적(무대 제외)과 2% 안에서 일치
    pts = g.profile(cfg)
    k = next(i for i, q in enumerate(pts) if q[2] == "roof")
    lower = [(q[0], q[1]) for q in pts[:k]]
    upper = [(q[0], q[1]) for q in pts[k:]]
    r = np.linspace(0, cfg["radius"], 20001)[:-1] + cfg["radius"] / 40000
    h = np.array([g._interp_profile(upper, x) - g._interp_profile(lower, x) for x in r])
    V = np.sum(2 * np.pi * r * h) * (r[1] - r[0])
    for x0, x1, y0, y1, z0, z1 in g.obstacles(cfg):
        V -= (x1 - x0) * (y1 - y0) * (z1 - z0)
    assert abs(mesh.volume() - V) / V < 0.02


def test_area_by_material_adds_up(mesh):
    assert abs(sum(mesh.area_by_material().values()) - mesh.areas.sum()) < 1e-6
    assert {"audience_seated", "audience_floor", "roof", "led_screen", "seats_empty"} <= set(mesh.material)
    assert "drape" not in set(mesh.material)


def test_screen_is_vertical_and_fits(cfg, mesh):
    # 무대 뒤 스크린: 앞면이 바닥에 수직이고 관객 쪽(+x)을 본다, 객석과 겹치지 않는다
    scr = mesh.material == "led_screen"
    n = mesh.normals[scr]
    front = n[:, 0] > 0.99
    assert front.any() and np.allclose(n[front][:, 2], 0)
    x0, x1, hw, h = cfg["screen"]
    assert np.hypot(x0, hw) < cfg["floor_radius"]
    assert h < cfg["eave"]


def test_roof_curvature_kept(cfg):
    # 지붕은 처마와 정점을 지나는 구형 캡 그대로
    pts = g.profile(cfg)
    roof = [(r, z) for r, z, k in pts if k == "roof" or k is None]
    rise = cfg["apex"] - cfg["eave"]
    Rc = (cfg["radius"] ** 2 + rise ** 2) / (2 * rise)
    for r, z in roof:
        assert abs(r ** 2 + (z - (cfg["apex"] - Rc)) ** 2 - Rc ** 2) < 1e-6 * Rc ** 2


def test_positions_inside_and_pa_left_is_left(cfg):
    for key in ("seat", "pa_left", "pa_right"):
        assert g.is_inside(cfg, cfg[key]), key
    assert cfg["pa_left"][1] > 0 > cfg["pa_right"][1]
    assert cfg["seat"][:2] == [0.0, 0.0]           # 플로어 중앙 (확정 결정)


def test_calibration_hits_target(mesh):
    liner, rt, ok = g.calibrate_roof(mesh, 1.8)
    assert ok and 0.0 < liner < 1.0
    assert abs(rt[g.I500] - 1.8) / 1.8 < 0.01


def test_unreachable_target_is_reported(mesh):
    # 막 지붕(라이너 0)일 때보다 긴 잔향은 만들 수 없다
    _, _, ok = g.calibrate_roof(mesh, 4.0)
    assert not ok


def test_empty_hall_reverberates_longer(cfg, mesh):
    liner, rt, _ = g.calibrate_roof(mesh, 1.8)
    rt_empty = g.eyring_rt60(g.build_mesh(g.load_arena({"occupied": False})), liner)
    assert np.all(rt_empty > rt)


def test_stl_export(tmp_path, mesh):
    p = tmp_path / "arena.stl"
    mesh.to_stl(p)
    assert p.read_text().count("facet normal") == len(mesh.faces)
