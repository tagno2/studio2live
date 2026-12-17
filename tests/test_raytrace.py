import numpy as np
import pytest

from arena360 import geometry as g
from arena360.dsp import C_SOUND, FS
from arena360.analysis import decay_time
from arena360.raytrace import RayTracer, arena_irs

BOX = (30.0, 20.0, 10.0)
SRC, LIS = [5.0, 10.0, 5.0], [20.0, 10.0, 5.0]
NO_AIR = [0.0] * 9


def box_materials(alpha, scatter):
    return {"wall": {"alpha": [alpha] * 9, "scatter": [scatter] * 9}}


def test_direct_energy_is_one_over_r_squared():
    # 에너지 단위: 직접음 = 1/d² (IR 진폭 제곱 합과 같은 단위)
    rt = RayTracer(g.box_mesh(*BOX), box_materials(0.99, 0.0), n_rays=200_000, r_rec=1.0,
                   tmax=0.2, skip_order=-1, air_db_per_m=NO_AIR)
    det = rt.run(SRC, LIS, seed=3)
    E = det.energy(0.0)[:, 4]
    direct = E[det.time < 15.5 / C_SOUND].sum()
    assert abs(direct * 15.0 ** 2 - 1.0) < 0.15


def test_diffuse_box_matches_eyring():
    a = 0.3
    rt = RayTracer(g.box_mesh(*BOX), box_materials(a, 1.0), n_rays=20_000, r_rec=2.0, tmax=3.0,
                   air_db_per_m=NO_AIR)
    det = rt.run(SRC, LIS, seed=1)
    V = np.prod(BOX)
    S = 2 * (BOX[0] * BOX[1] + BOX[0] * BOX[2] + BOX[1] * BOX[2])
    eyring = 0.161 * V / (-S * np.log(1 - a))
    assert abs(det.rt60(0.0)[4] - eyring) / eyring < 0.12


def test_low_order_specular_paths_left_to_ism():
    # 정반사만 하는 상자에서는 3차 이상 경로만 기록된다 (0~2차는 ism.py 몫)
    rt = RayTracer(g.box_mesh(*BOX), box_materials(0.1, 0.0), n_rays=50_000, r_rec=1.0, tmax=0.5,
                   air_db_per_m=NO_AIR)
    det = rt.run(SRC, LIS, seed=2)
    from boxroom import image_sources
    pos, k = image_sources(BOX, SRC, 3)
    d3 = np.linalg.norm(pos[k == 3] - np.array(LIS), axis=1).min()
    assert det.dist.min() > d3 - 2.0                     # 수신 구 반경만큼 여유


def test_same_seed_same_result():
    rt = RayTracer(g.box_mesh(*BOX), box_materials(0.2, 0.5), n_rays=2_000, tmax=1.0)
    a, b = rt.run(SRC, LIS, seed=5), rt.run(SRC, LIS, seed=5)
    assert np.array_equal(a.dist, b.dist) and np.array_equal(a.G, b.G)


@pytest.fixture(scope="module")
def arena_det():
    cfg = g.load_arena()
    return cfg, RayTracer(g.build_mesh(cfg), n_rays=30_000).run(cfg["pa_left"], cfg["seat"], seed=0)


def test_roof_liner_calibration(arena_det):
    # 경로는 흡음과 무관 → 라이너 비율만 바꿔 다시 계산. 라이너가 많을수록 잔향이 짧다
    _, det = arena_det
    rt0, rt1 = det.rt60(0.0), det.rt60(1.0)
    assert rt1[3] < rt0[3]
    liner, rt, ok = det.calibrate(1.6)
    assert ok and 0 < liner < 1 and abs(rt[3] - 1.6) / 1.6 < 0.02


@pytest.mark.parametrize("pa_model", ["array", "point"])
def test_arena_irs_shape_symmetry_and_decay(pa_model):
    irs, delays, rep = arena_irs(rt60_500=1.6, rng=np.random.default_rng(0), n_rays=20_000,
                                 ir_seconds=3.0, pa_model=pa_model)
    assert len(irs) == 2 and irs[0].shape == (16, 3 * FS)
    assert delays[0] == delays[1]
    e = [np.sum(ir[0] ** 2) for ir in irs]
    assert abs(e[0] - e[1]) / e[0] < 0.15                 # 좌우 대칭
    if pa_model == "array":
        # 메인 직접음은 앰비소닉에서 빠져 report["direct"]에 (압력 IR, 방위, 고각)으로 온다
        d = rep["direct"]
        assert len(d) == 2 and d[0][0].shape == (3 * FS,)
        assert abs(int(np.argmax(np.abs(d[0][0]))) - delays[0]) <= 2
        assert d[0][1] > 0 > d[1][1] and d[0][2] > 0           # 왼쪽 PA = 방위 +, 위쪽
        # 앰비소닉에 남은 직접음 자리 값은 직접음 크기보다 훨씬 작다 (빠졌는지)
        assert abs(irs[0][0][delays[0]]) < 0.3 * np.abs(d[0][0]).max()
    else:
        # 직접음이 제자리에 있다
        assert abs(int(np.argmax(np.abs(irs[0][0]))) - delays[0]) <= 2
        # 왼쪽 PA → 앰비소닉 Y(ACN 1) 채널 직접음이 + (왼쪽)
        assert irs[0][1][delays[0]] > 0 > irs[1][1][delays[1]]
    assert rep["reached"]
    # 계획 문서 검증 기준 (500 Hz RT60 목표 ±10%): 무대 위 무지향 음원 보정값, 그리고 중앙 좌석 PA IR의 T30
    assert abs(rep["rt60_raytrace"][3] - 1.6) / 1.6 < 0.10
    if pa_model == "array":
        assert abs(decay_time(irs[0][0], 500) - 1.6) / 1.6 < 0.10


def test_rays_entering_from_behind_are_dropped():
    # 면 뒤쪽에서 닿는 광선(수치 오차로 샌 광선)은 갇혀 잔향을 늘이지 않도록 버린다.
    # 상자 밖에서 쏘면 모든 광선이 바깥(뒤쪽)에서 닿으므로 에너지가 전혀 쌓이지 않아야 한다
    mesh = g.box_mesh(*BOX)
    det = RayTracer(mesh, box_materials(0.1, 0.0), n_rays=2000, air_db_per_m=NO_AIR).run(
        [-5.0, 10.0, 5.0], LIS, seed=0)
    assert len(det.dist) == 0
    k = int(np.ceil(40.0 / (det.dt * C_SOUND)))           # 바깥 첫 구간(40 m 이내) 뒤로는 에너지 없음
    assert det.G[:, :, k:].sum() == 0


def test_calibration_trace_averages_seeds():
    # 보정용 추적은 시드 여러 개의 전역 감쇠 평균 (2026-12-15 사용자 결정: 3개)
    from arena360.raytrace import calibration_trace, measure_source
    cfg = g.load_arena()
    tr = RayTracer(g.build_mesh(cfg), n_rays=5_000)
    seat = np.asarray(cfg["seat"], float)
    avg = calibration_trace(tr, cfg, seat, seed=11, n_seeds=2)
    a = tr.run(measure_source(cfg), seat, 11).G
    b = tr.run(measure_source(cfg), seat, 1011).G
    assert np.allclose(avg.G, (a + b) / 2)
