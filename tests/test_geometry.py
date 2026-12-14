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
    x0, x1, hw, _ = cfg["stage"]
    under_stage = (c[:, 2] < 1e-6) & (c[:, 0] >= x0) & (c[:, 0] <= x1) & (np.abs(c[:, 1]) <= hw)
    stage_bottom = mesh.obstacle & (n[:, 2] < -0.9)    # 플로어에 닿은 무대 밑면은 제외
    for i in np.where(~stage_bottom & ~under_stage)[0]:
        assert g.is_inside(cfg, c[i] + 0.05 * n[i]), (i, mesh.material[i], c[i])


def test_volume_matches_revolved_profile(cfg, mesh):
    # 단면을 회전시킨 해석 체적(무대 제외)과 2% 안에서 일치
    pts = g.profile(cfg)
    k = next(i for i, q in enumerate(pts) if q[2] == "roof")
    lower = [(q[0], q[1]) for q in pts[:k]]
    upper = [(q[0], q[1]) for q in pts[k:]]
    r = np.linspace(0, cfg["radius"], 20001)[:-1] + cfg["radius"] / 40000
    h = np.array([g._interp_profile(upper, x) - g._interp_profile(lower, x) for x in r])
    V = np.sum(2 * np.pi * r * h) * (r[1] - r[0])
    x0, x1, hw, sh = cfg["stage"]
    V -= (x1 - x0) * 2 * hw * sh
    assert abs(mesh.volume() - V) / V < 0.02


def test_area_by_material_adds_up(mesh):
    assert abs(sum(mesh.area_by_material().values()) - mesh.areas.sum()) < 1e-6
    assert {"audience_seated", "audience_floor", "roof", "drape"} <= set(mesh.material)


def test_positions_inside_and_pa_left_is_left(cfg):
    for key in ("seat", "pa_left", "pa_right"):
        assert g.is_inside(cfg, cfg[key]), key
    assert cfg["pa_left"][1] > 0 > cfg["pa_right"][1]
    assert cfg["seat"][:2] == [0.0, 0.0]           # 플로어 중앙 (확정 결정)


def test_calibration_hits_target(mesh):
    liner, rt, ok = g.calibrate_roof(mesh, 2.0)
    assert ok and 0.0 < liner < 1.0
    assert abs(rt[g.I500] - 2.0) / 2.0 < 0.01


def test_unreachable_target_is_reported(mesh):
    # 막 지붕(라이너 0)일 때보다 긴 잔향은 만들 수 없다
    _, _, ok = g.calibrate_roof(mesh, 4.0)
    assert not ok


def test_empty_hall_reverberates_longer(cfg, mesh):
    liner, rt, _ = g.calibrate_roof(mesh, 2.0)
    rt_empty = g.eyring_rt60(g.build_mesh(g.load_arena({"occupied": False})), liner)
    assert np.all(rt_empty > rt)


def test_stl_export(tmp_path, mesh):
    p = tmp_path / "arena.stl"
    mesh.to_stl(p)
    assert p.read_text().count("facet normal") == len(mesh.faces)
