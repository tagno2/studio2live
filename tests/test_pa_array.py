import numpy as np
import pytest

from arena360 import geometry as g
from arena360 import pa_array as pa
from arena360.ism import to_listener_angles


@pytest.fixture(scope="module")
def system():
    cfg = g.load_arena()
    return cfg, pa.build_system(cfg)


def test_common_arena_layout(system):
    cfg, groups = system
    names = [x.name for x in groups]
    assert names == ["main_L", "main_R", "flown_sub_L", "flown_sub_R", "ground_sub"]
    mains = groups[:2]
    for m, key in zip(mains, ("pa_left", "pa_right")):
        assert len(m.boxes) == 12
        assert np.allclose(m.center, cfg[key], atol=1e-6)        # 음향 중심 = 설정 위치
        assert abs(m.boxes[:, 2].max() - cfg["eave"]) <= 2.0       # 꼭대기 ≈ 처마
        # J자: 아래로 갈수록 더 아래를 겨눈다
        assert np.all(np.diff(m.aims[:, 2]) < 0)
    # 좌우 대칭 (y 반전)
    assert np.allclose(mains[0].boxes * [1, -1, 1], mains[1].boxes)
    assert np.allclose(mains[0].power, mains[1].power[:, :, :][:, (-np.arange(pa.N_AZ)) % pa.N_AZ, :],
                       rtol=1e-6, atol=1e-12)
    for grp in groups:
        for p in grp.boxes:
            assert g.is_inside(cfg, p), (grp.name, p)
    # 왼쪽 메인은 청취자 왼쪽에 들린다
    az, _ = to_listener_angles(mains[0].center - np.asarray(cfg["seat"]))
    assert az > 0


def test_seat_normalized_and_roof_quieter(system):
    cfg, groups = system
    seat = np.asarray(cfg["seat"], float)
    main = groups[0]
    a = main.amp((seat - main.center)[None, :])[0]
    assert np.allclose(a[3:], 1.0)                                 # 좌석 방향 직접음 평탄 (튜닝 가정)
    up = main.amp(np.array([[0.0, 0.0, 1.0]]))[0]
    assert np.all(up[4:] < 0.5)                                    # 고역은 지붕 쪽으로 6 dB 넘게 덜 간다
    back = main.amp(np.array([[-1.0, 0.0, 0.0]]))[0]
    assert np.all(back[4:] < 0.5)                                  # 무대 뒤쪽으로도 덜 간다


def test_crossover_sums_to_one():
    f = np.geomspace(10, 20000, 200)
    s = pa.crossover(f, "main") + pa.crossover(f, "sub")
    assert np.allclose(s, 1.0)
    assert pa.crossover(np.array([40.0]), "sub")[0] > 0.9
    assert pa.crossover(np.array([200.0]), "main")[0] > 0.95


def test_ground_sub_arc_delay(system):
    _, groups = system
    gs = groups[-1]
    assert gs.delays[0] > 0 and gs.delays[len(gs.delays) // 2] < gs.delays[0]


def test_ear_tuning_limits_and_target():
    from arena360.dsp import FS
    from scipy import signal
    T = FS
    # 저역이 부푼 가짜 BRIR: 직접음 + 300 Hz 아래 +8 dB → EQ는 깎되 6 dB까지, 보정 범위(약 10 kHz) 위는 0
    x = np.zeros((2, T))
    x[:, 1000] = 1.0
    lo = signal.lfilter(*signal.butter(2, 300, fs=FS), x, axis=-1)
    br = x + 1.5 * lo
    out, eq = pa.ear_tuning([br, br], 1000)
    vals = np.array(list(eq.values()))
    assert vals.max() <= 3.0 + 1e-9 and vals.min() >= -6.0 - 1e-9
    assert eq[min(eq, key=lambda c: abs(c - 200))] < -2.0             # 200 Hz 부근은 깎는다
    Y = np.abs(np.fft.rfft(out[0][0])) / np.abs(np.fft.rfft(br[0]))
    f = np.fft.rfftfreq(T, 1 / FS)
    top = pa.EAR_EQ_TOP_HZ * 2 ** (1 / 3)
    assert np.allclose(Y[f > top + 1], 1.0, atol=1e-6)               # 보정 범위 위쪽은 그대로
    assert abs(pa.ear_target_db([63.0])[0] - pa.EAR_EQ_LF_SHELF_DB) < 1e-9
    assert pa.ear_target_db([200.0])[0] == 0.0


def test_air_compensation_restores_high_band():
    from arena360.dsp import FS
    T = 8192
    x = np.zeros((1, T)); x[0, 100] = 1.0
    y = pa.air_compensate(x, 32.0, T)
    Y = np.abs(np.fft.rfft(y[0])); f = np.fft.rfftfreq(T, 1 / FS)
    g16 = 20 * np.log10(Y[np.argmin(np.abs(f - 16000))])
    assert abs(g16 - 0.30 * 32) < 0.5                         # 16 kHz 공기 흡수 0.30 dB/m × 32 m
    assert abs(20 * np.log10(Y[np.argmin(np.abs(f - 500))])) < 0.2
