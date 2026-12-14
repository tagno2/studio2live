import numpy as np
import pytest

from arena360.analysis import decay_time
from arena360.venue import Venue, load_venue


@pytest.fixture(scope="module")
def ir_and_venue():
    v = Venue(load_venue(), rt60_500=2.3)
    irs, delays = v.pa_irs(np.random.default_rng(0))
    return irs, delays, v


@pytest.mark.parametrize("fc,band", [(500, 3), (1000, 4), (2000, 5)])
def test_rt60_within_10_percent(ir_and_venue, fc, band):
    # 계획 문서 검증 기준: 목표 대비 옥타브 대역별 ±10%
    irs, _, v = ir_and_venue
    t30 = decay_time(irs[0][0], fc)
    assert abs(t30 - v.rt[band]) / v.rt[band] < 0.10


def test_pa_left_is_on_the_left(ir_and_venue):
    _, delays, v = ir_and_venue
    az_l = v.to_listener(np.array(v.cfg["pa_left"]))[0]
    az_r = v.to_listener(np.array(v.cfg["pa_right"]))[0]
    assert az_l > 0 > az_r
    assert delays[0] == delays[1]   # 중앙 좌석이므로 좌우 대칭
