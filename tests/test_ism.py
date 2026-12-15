import numpy as np
import pytest

from arena360 import geometry as g
from arena360.dsp import C_SOUND, FS
from arena360.ism import ImageSourceModel, to_listener_angles
from arena360.venue import Venue, load_venue


@pytest.fixture(scope="module")
def shoebox():
    v = Venue(load_venue(), rt60_500=2.3)
    mesh = g.box_mesh(*v.dim)
    mats = {"wall": {"alpha": list(1 - v.beta ** 2), "scatter": [0.0] * len(g.BANDS)}}
    return v, ImageSourceModel(mesh, materials=mats, scatter=False, air_db_per_m=v.air)


def test_shoebox_matches_venue_image_sources(shoebox):
    # 슈박스에서는 다면체 이미지 소스가 venue.py의 해석적 이미지 소스와 같아야 한다 (2차까지 25개)
    v, m = shoebox
    src, lis = np.array(v.cfg["pa_left"]), v.listener
    pos, k = v.image_sources(src, 2)
    dist_ref = np.linalg.norm(pos - lis, axis=1)
    o = np.argsort(dist_ref)
    arr = m.arrivals(src, lis, 2)
    assert len(arr["dist"]) == len(dist_ref) == 25
    assert np.allclose(arr["dist"], dist_ref[o], atol=1e-6)
    assert np.array_equal(np.sort(arr["order"]), np.sort(k))
    # 대역 진폭: 반사 계수^k / r × 공기 흡음
    amp_ref = (v.beta[None, :] ** k[o][:, None]) / dist_ref[o][:, None] \
        * 10 ** (-v.air[None, :] * dist_ref[o][:, None] / 20)
    assert np.allclose(m.band_gains(arr), amp_ref, rtol=1e-9)


def test_shoebox_direct_direction_and_delay(shoebox):
    v, m = shoebox
    src = np.array(v.cfg["pa_left"])
    ir, arr = m.early_ir(src, v.listener, 8192, max_order=0)
    az, el, r = v.to_listener(src)
    a2, e2 = to_listener_angles(arr["first_dir"][0])
    assert np.isclose(np.radians(a2), az) and np.isclose(np.radians(e2), el)
    peak = int(np.argmax(np.abs(ir[0])))
    assert abs(peak - r / C_SOUND * FS) <= 2


@pytest.fixture(scope="module")
def arena():
    cfg = g.load_arena()
    mesh = g.build_mesh(cfg)
    return cfg, ImageSourceModel(mesh)


def test_arena_left_right_mirror(arena):
    cfg, m = arena
    a = m.arrivals(cfg["pa_left"], cfg["seat"])
    b = m.arrivals(cfg["pa_right"], cfg["seat"])
    assert np.allclose(a["dist"], b["dist"])
    az_a, el_a = to_listener_angles(a["first_dir"])
    az_b, el_b = to_listener_angles(b["first_dir"])
    assert np.allclose(az_a, -az_b, atol=1e-6) and np.allclose(el_a, el_b)
    assert az_a[0] > 0                                   # 왼쪽 PA는 왼쪽에서 들린다


def test_arena_has_floor_and_roof_reflections(arena):
    cfg, m = arena
    arr = m.arrivals(cfg["pa_left"], cfg["seat"])
    assert arr["order"][0] == 0
    first = [m.mesh.material[np.where(m.group == p)[0][0]] for p in arr["planes"][arr["order"] == 1][:, 0]]
    assert "audience_floor" in first and "roof" in first


def test_screen_blocks_path(arena):
    # 스크린 뒤 음원 → 중앙 좌석 직접음은 스크린에 가려야 한다
    cfg, m = arena
    src = [-25.0, 0.0, 10.0]
    assert m.mesh.contains(src)
    arr = m.arrivals(src, cfg["seat"], max_order=0)
    assert len(arr["dist"]) == 0


def test_launch_direction_and_directivity_gain():
    cfg = g.load_arena()
    m = ImageSourceModel(g.build_mesh(cfg))
    src, seat = np.array(cfg["pa_left"]), np.array(cfg["seat"])
    arr = m.arrivals(src, seat)
    d = (seat - src) / np.linalg.norm(seat - src)
    assert np.allclose(arr["launch"][arr["order"] == 0][0], d)
    # 지붕 반사는 위로 나간다
    roof = [k for k, row in enumerate(arr["planes"])
            if arr["order"][k] == 1 and m.mesh.material[np.where(m.group == row[0])[0][0]] == "roof"]
    assert roof and arr["launch"][roof[0]][2] > 0
    # 지향 이득 함수: 위로 나가는 경로만 절반으로 줄이면 반사음만 줄고 직접음은 그대로
    half_up = lambda u: np.where(u[:, 2:3] > 0, 0.5, 1.0) * np.ones((len(u), len(g.BANDS)))
    g0, g1 = m.band_gains(arr), m.band_gains(arr, amp=half_up)
    assert np.allclose(g1[arr["order"] == 0], g0[arr["order"] == 0])
    assert np.allclose(g1[roof[0]], 0.5 * g0[roof[0]])
