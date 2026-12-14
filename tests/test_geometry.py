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


def test_normals_point_into_air(mesh):
    # 각 면 중심에서 법선 방향으로 조금 나간 점은 공기 영역 안이어야 한다 (반직선 교차 판정)
    n, c = mesh.normals, mesh.centroids
    probes = c + 0.05 * n
    for i, p in enumerate(probes):
        if p[2] < 0.0 or mesh.contains(p):
            continue
        # 무대·스크린 밑에 깔린 플로어 면, 스크린에 맞붙은 무대 뒷면만 예외
        assert mesh.material[i] in ("audience_floor", "floor_empty", "stage", "led_screen"), (i, c[i])


def test_probe_points_outside_are_rejected(cfg, mesh):
    assert mesh.contains(cfg["seat"])
    assert not mesh.contains([0.0, 0.0, -1.0])            # 바닥 아래
    assert not mesh.contains([0.0, 0.0, cfg["apex"] + 1])  # 지붕 위
    x0, x1, hw, h = cfg["stage"]
    assert not mesh.contains([(x0 + x1) / 2, 0.0, h / 2])  # 무대 데크 속


def test_volume_matches_revolved_profile(cfg, mesh):
    # 방위마다 단면을 적분한 해석 체적(무대·스크린 제외)과 2% 안에서 일치
    M = 360
    r = np.linspace(0, cfg["radius"], 3001)[:-1] + cfg["radius"] / 6000
    V = 0.0
    for ph in (np.arange(M) + 0.5) * 2 * np.pi / M:
        pts = g.profile(cfg, ph)
        k = next(i for i, q in enumerate(pts) if q[2] == "roof")
        lower = [(q[0], q[1]) for q in pts[:k]]
        upper = [(q[0], q[1]) for q in pts[k:]]
        h = np.array([g._interp_profile(upper, x) - g._interp_profile(lower, x) for x in r])
        V += np.sum(r * h) * (r[1] - r[0]) * 2 * np.pi / M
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
    assert np.hypot(x0, hw) < g.floor_radius_at(cfg, np.arctan2(hw, x0))   # 플로어 위에 선다
    assert cfg["eave"] - 2.0 <= h < cfg["eave"]                               # 처마 높이와 비슷
    sx0, sx1, shw, _ = cfg["stage"]
    assert hw == shw and x1 == sx0                                            # 무대 폭, 무대 뒤


def test_pa_top_near_eave(cfg):
    for key in ("pa_left", "pa_right"):
        top = cfg[key][2] + cfg["pa_length"] / 2
        assert abs(top - cfg["eave"]) <= 2.0
        assert abs(cfg[key][1]) > cfg["screen"][2]                           # 스크린 바깥쪽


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
