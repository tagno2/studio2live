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
    # 3차에서 일반 최소제곱은 고역 ILD를 크게 잃는다. MagLS는 크기를 맞추므로 참값에 더 가깝다
    ir, az, el, fs = hrtf.load_sofa(synth_sofa)
    f = np.fft.rfftfreq(binaural.HRIR_LEN, 1 / FS)
    hi = (f > 3000) & (f < 10000)
    y = sh(3, np.pi / 2, 0.0)[0]
    ild = []
    for fc in (None, 1e9):                                      # 1e9 = 모든 주파수에서 일반 최소제곱
        B = np.abs(np.fft.rfft(np.einsum("c,cen->en", y, binaural.magls_filters(ir, az, el, fs, f_cut=fc)),
                               axis=-1))
        ild.append(20 * np.log10(B[0, hi].mean() / B[1, hi].mean()))
    # 참값: 확산음장 등화한 원래 HRTF의 같은 방향 ILD
    i = int(np.argmin(np.abs(np.angle(np.exp(1j * (az - np.pi / 2)))) + np.abs(el)))
    Ht = binaural._diffuse_eq(np.fft.rfft(ir, binaural.HRIR_LEN, axis=-1))[i]
    true = 20 * np.log10(np.abs(Ht[0, hi]).mean() / np.abs(Ht[1, hi]).mean())
    assert abs(ild[0] - true) < abs(ild[1] - true) - 1.0       # MagLS가 참값에 1 dB 넘게 더 가깝다
    assert ild[0] > ild[1] + 3.0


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


def test_magls_filters_are_causal(synth_sofa):
    # 비인과 성분이 창에 잘리지 않도록 지연시켜 둔다: 끝 1/4에 남는 에너지가 아주 작아야 한다
    ir, az, el, fs = hrtf.load_sofa(synth_sofa)
    h = binaural.magls_filters(ir, az, el, fs)
    e = (h ** 2).sum(axis=(0, 1))
    assert e[-binaural.HRIR_LEN // 4:].sum() < 0.01 * e.sum()


def test_render_direct_matches_decoder_alignment(synth_sofa):
    # 직접음 HRIR 렌더링과 앰비소닉 디코딩이 같은 지연·같은 쪽을 가리킨다
    p = np.zeros(1000)
    p[100] = 1.0
    y = binaural.render_direct(p, np.pi / 2, 0.0, str(synth_sofa))
    a = np.einsum("c,cn->cn", sh(3, np.pi / 2, 0.0)[0], np.tile(p, (16, 1)))
    z = binaural.decode(a, 3, hrtf=str(synth_sofa))
    assert y.shape == z.shape
    # 저역(1 kHz 아래)은 최소제곱 디코딩이 HRTF를 그대로 재현하므로 두 경로의 지연이 같아야 한다
    from scipy import signal
    sos = signal.butter(4, 1000, fs=FS, output="sos")
    yl, zl = signal.sosfiltfilt(sos, y[0]), signal.sosfiltfilt(sos, z[0])
    lag = int(np.argmax(signal.correlate(yl, zl))) - (len(zl) - 1)
    assert abs(lag) <= 2
    assert np.sum(y[0] ** 2) > 3 * np.sum(y[1] ** 2)              # 왼쪽 음원 → 왼귀
