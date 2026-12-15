import numpy as np
import pytest

from arena360 import binaural, hrtf
from arena360.ambisonics import fib_sphere, sh
from arena360.dsp import FS


@pytest.fixture(scope="module")
def synth_sofa(tmp_path_factory):
    # 구형 머리 모델로 만든 가짜 SOFA (좌우 대칭 격자 1800방향, 44.1 kHz로 저장해 재표본화도 검사).
    # 실제 KU100 격자(Lebedev)처럼 좌우 대칭이 되도록 격자를 거울상으로 늘리고 오른귀 = 왼귀 거울상으로 둔다
    az, el = fib_sphere(900)
    az, el = np.r_[az, -az], np.r_[el, el]
    H = np.array([binaural.sphere_hrir(a, e, 256) for a, e in zip(az, el)])
    H[:, 1] = np.array([binaural.sphere_hrir(-a, e, 256)[0] for a, e in zip(az, el)])
    ir = np.fft.irfft(H, 256, axis=-1)
    from scipy import signal
    ir44 = signal.resample_poly(ir, 147, 160, axis=-1)
    p = tmp_path_factory.mktemp("sofa") / "synth.sofa"
    hrtf.write_sofa(p, ir44, az, el, 44100)
    return p


def test_load_sofa_roundtrip(synth_sofa):
    ir, az, el, fs = hrtf.load_sofa(synth_sofa)
    assert ir.shape[:2] == (1800, 2) and fs == 44100
    a0, e0 = fib_sphere(900)
    assert np.allclose(np.cos(az[:900]), np.cos(a0)) and np.allclose(np.sin(az[:900]), np.sin(a0))
    assert np.allclose(el[:900], e0)


def test_magls_keeps_left_right_and_level(synth_sofa):
    ir, az, el, fs = hrtf.load_sofa(synth_sofa)
    h = binaural.magls_filters(ir, az, el, fs)
    assert h.shape == (16, 2, binaural.HRIR_LEN) and np.isfinite(h).all()
    f = np.fft.rfftfreq(binaural.HRIR_LEN, 1 / FS)
    hi = (f > 3000) & (f < 10000)
    for a_deg, louder in ((90, 0), (-90, 1)):
        y = sh(3, np.deg2rad(a_deg), 0.0)[0]                    # 평면파 인코딩
        b = np.einsum("c,cen->en", y, h)
        B = np.abs(np.fft.rfft(b, axis=-1))
        ild = 20 * np.log10(np.mean(B[louder, hi]) / np.mean(B[1 - louder, hi]))
        assert ild > 6.0                                        # 가까운 귀가 확실히 크다
    # 정면 음원: 양 귀 크기가 같다
    y = sh(3, 0.0, 0.0)[0]
    B = np.abs(np.fft.rfft(np.einsum("c,cen->en", y, h), axis=-1))
    assert abs(20 * np.log10(np.mean(B[0, hi]) / np.mean(B[1, hi]))) < 0.5


def test_magls_keeps_more_high_frequency_ild_than_plain_ls(synth_sofa):
    # 3차에서 일반 최소제곱은 고역 ILD를 크게 잃는다. MagLS는 크기를 맞추므로 더 많이 남긴다
    ir, az, el, fs = hrtf.load_sofa(synth_sofa)
    f = np.fft.rfftfreq(binaural.HRIR_LEN, 1 / FS)
    hi = (f > 3000) & (f < 10000)
    y = sh(3, np.pi / 2, 0.0)[0]
    ild = []
    for fc in (None, 1e9):                                      # 1e9 = 모든 주파수에서 일반 최소제곱
        B = np.abs(np.fft.rfft(np.einsum("c,cen->en", y, binaural.magls_filters(ir, az, el, fs, f_cut=fc)),
                               axis=-1))
        ild.append(20 * np.log10(B[0, hi].mean() / B[1, hi].mean()))
    assert ild[0] > ild[1] + 5.0


def test_resolve_falls_back_to_sphere_without_file(tmp_path, monkeypatch):
    monkeypatch.setenv("ARENA360_CACHE", str(tmp_path))
    monkeypatch.delenv("ARENA360_HRTF", raising=False)
    monkeypatch.setattr(hrtf, "KU100_URL", "http://127.0.0.1:9/none.sofa")   # 일부러 실패
    logs = []
    assert binaural.resolve("ku100", log=logs.append) == "sphere"
    assert any("구형 머리" in m for m in logs)


def test_resolve_uses_env_file(synth_sofa, monkeypatch):
    monkeypatch.setenv("ARENA360_HRTF", str(synth_sofa))
    assert binaural.resolve("ku100") == str(synth_sofa)
    assert binaural.decoder(hrtf=str(synth_sofa)).shape == (16, 2, binaural.HRIR_LEN)


def test_real_ku100_if_available():
    # 실제 KU100 파일이 캐시에 있을 때만 (네트워크 없는 환경에서는 데이터가 없으므로 건너뜀)
    p = hrtf.ku100_path(download=False)
    if p is None:
        pytest.skip("KU100 SOFA 파일 없음")
    ir, az, el, fs = hrtf.load_sofa(p)
    assert ir.shape == (2702, 2, 128) and fs == 48000
    h = binaural.magls_filters(ir, az, el, fs)
    f = np.fft.rfftfreq(binaural.HRIR_LEN, 1 / FS)
    hi = (f > 3000) & (f < 10000)
    y = sh(3, np.pi / 2, 0.0)[0]
    B = np.abs(np.fft.rfft(np.einsum("c,cen->en", y, h), axis=-1))
    assert 20 * np.log10(B[0, hi].mean() / B[1, hi].mean()) > 12.0   # 왼쪽 음원 → 왼귀가 크다
