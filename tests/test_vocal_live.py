"""보컬 실사화 (arena360.vocal_live) 테스트. 피치 처리는 2026-12-18 사용자 결정으로 뺐다. 분리 모델·torch 없이 돈다 (분리 함수 대체, YIN 음정 추적)."""
import numpy as np
import pytest

from arena360.dsp import FS
from arena360.vocal_live import VocalLiveOptions, process, process_vocal
from arena360.vocal_live import f0 as f0_mod, texture

OFF = dict(formant_k=1.0, body_scale=0.0, breath_db=0.0, f0_method="yin")


def _voice(freqs, dur=0.7, gap=0.3, seed=0):
    """모음 비슷한 배음 톤 (포먼트 700/1200 Hz) 음 여러 개 + 음 사이 숨(대역 잡음). (2, N), 음 구간 목록."""
    rng = np.random.default_rng(seed)
    out, spans, t0 = [], [], 0
    for f in freqs:
        n = int(dur * FS)
        t = np.arange(n) / FS
        x = np.zeros(n)
        for h in range(1, 30):
            fh = h * f
            if fh > 8000:
                break
            amp = np.exp(-0.5 * ((fh - 700) / 250) ** 2) + 0.6 * np.exp(-0.5 * ((fh - 1200) / 300) ** 2) + 0.05 / h
            x += amp * np.sin(2 * np.pi * fh * t)
        x *= np.minimum(1, np.minimum(t, t[::-1]) / 0.02)
        out.append(0.1 * x / np.abs(x).max())
        spans.append((t0, t0 + n))
        g = int(gap * FS)
        b = rng.normal(0, 1, g)
        b = np.convolve(b, np.ones(4) / 4, mode="same") * np.hanning(g) * 0.004
        out.append(b)
        t0 += n + g
    v = np.concatenate(out)
    return np.vstack([v, v]), spans


def _mix(vocal):
    t = np.arange(vocal.shape[1]) / FS
    inst = 0.05 * np.vstack([np.sin(2 * np.pi * 110 * t), np.sin(2 * np.pi * 165 * t)])
    return inst + vocal


def test_all_off_is_exact_null():
    v, _ = _voice([220, 330])
    mix = _mix(v)
    y, _ = process(mix, VocalLiveOptions(**OFF), log=lambda *a: None,
                   separate=lambda m, log=None: v)
    assert np.array_equal(y, mix)


def test_deterministic_output():
    v, _ = _voice([220, 262, 330, 392, 440])
    mix = _mix(v)
    opt = VocalLiveOptions(f0_method="yin")
    sep = lambda m, log=None: v  # noqa: E731
    a, ra = process(mix, opt, log=lambda *x: None, separate=sep)
    b, rb = process(mix, opt, log=lambda *x: None, separate=sep)
    assert np.array_equal(a, b) and ra == rb
    assert ra["notes"] == 5


def test_yin_tracks_tone():
    v, spans = _voice([220.0])
    f0, voiced = f0_mod.track(v[0], FS, method="yin", log=lambda *a: None)
    s, e = spans[0]
    mid = f0[int(s / FS * 100) + 10:int(e / FS * 100) - 10]
    assert voiced[int(s / FS * 100) + 10:int(e / FS * 100) - 10].mean() > 0.9
    assert abs(1200 * np.log2(np.median(mid) / 220)) < 5


def test_formant_eq_lowers_centroid_and_keeps_level():
    v, _ = _voice([200.0], dur=1.0, gap=0.05)
    assert np.array_equal(texture.apply(v, 1.0, 0.0), v)
    y = texture.apply(v, 0.94, 0.0)

    def centroid(x):
        S = np.abs(np.fft.rfft(x[0])) ** 2
        f = np.fft.rfftfreq(x.shape[1], 1 / FS)
        return (S * f).sum() / S.sum()
    assert centroid(y) < centroid(v) * 0.98
    assert abs(20 * np.log10(np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(v ** 2)))) < 0.01


def test_breath_boost_only_in_gaps():
    v, spans = _voice([220, 247, 262], dur=0.6, gap=0.4)
    opt = VocalLiveOptions(**{**OFF, "breath_db": 6.0})
    y, rep = process_vocal(v, opt, log=lambda *a: None)
    assert rep["breath_s"] > 0.3
    s, e = spans[0]
    gs, ge = e + int(0.1 * FS), e + int(0.3 * FS)
    gain_gap = 20 * np.log10(np.std(y[0, gs:ge]) / np.std(v[0, gs:ge]))
    gain_note = 20 * np.log10(np.std(y[0, s + 4800:e - 4800]) / np.std(v[0, s + 4800:e - 4800]))
    assert gain_gap > 4.0 and abs(gain_note) < 0.1


@pytest.mark.parametrize("bad", [3])
def test_stem_length_matches_mix(tmp_path, bad):
    from arena360.dsp import write_wav
    from arena360.vocal_live.separate import load_stem
    p = tmp_path / "v.wav"
    write_wav(str(p), np.zeros((2, 100)))
    assert load_stem(str(p), 150).shape == (2, 150)
    assert load_stem(str(p), 50).shape == (2, 50)