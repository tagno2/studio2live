import numpy as np

from arena360 import pa
from arena360.dsp import FS


def _noise(seed, n=4 * FS):
    """핑크 노이즈 (1/3옥타브 대역 세기가 평탄 = 음악 평균 스펙트럼에 가깝다)."""
    X = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    x = np.fft.irfft(X, n)
    return 0.1 * x / np.std(x)


def test_voicing_reacts_to_side_guitars():
    # 가운데만 있는 믹스(좌우 같음)와 좌우 성분이 큰 믹스: 후자에서 보컬 부스트·기타 비켜 주기가 커야 한다
    m = _noise(0)
    mono = np.vstack([m, m])
    wide = np.vstack([m + _noise(1), m - _noise(1) * 0 + _noise(2)])
    a, b = pa.analyze_voicing(mono), pa.analyze_voicing(wide)
    assert a["guitar_carve"] == 0.0
    assert b["vocal_boost"] > a["vocal_boost"] and b["guitar_carve"] > 0
    for v in (a, b):
        assert 0 <= v["vocal_boost"] <= pa.VOICE_MAX_DB and 0 <= v["lowmid_cut"] <= 3.0


def test_apply_voicing_only_touches_mid_and_side_as_specified():
    m = _noise(3)
    x = np.vstack([m, m])                                   # S = 0
    y = pa.apply_voicing(x, {"vocal_boost": 3.0, "lowmid_cut": 0.0, "guitar_carve": 2.0})
    assert np.allclose(y[0], y[1])                          # S가 없으면 여전히 좌우 같음
    f = np.fft.rfftfreq(len(m), 1 / FS)
    G = np.abs(np.fft.rfft(y[0])) / np.maximum(np.abs(np.fft.rfft(m)), 1e-12)
    k = np.argmin(np.abs(f - 3000))
    assert abs(20 * np.log10(np.median(G[k - 20:k + 20])) - 3.0) < 0.5


def test_voicing_off_and_deterministic():
    x = np.vstack([_noise(4), _noise(5)])
    assert np.array_equal(pa.pa_process(x, voicing="auto"), pa.pa_process(x, voicing="auto"))
    assert not np.allclose(pa.pa_process(x, voicing="auto"), pa.pa_process(x, voicing="off"))
