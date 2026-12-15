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
