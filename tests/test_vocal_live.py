"""보컬 실사화 (arena360.vocal_live) 테스트. 분리 모델·torch 없이 돈다 (분리 함수 대체, YIN 음정 추적)."""
import numpy as np
import pytest

from arena360.dsp import FS
from arena360.vocal_live import VocalLiveOptions, process, process_vocal
from arena360.vocal_live import f0 as f0_mod, notes as notes_mod, pitch, texture

OFF = dict(formant_k=1.0, body_scale=0.0, pitch_cents=0.0, vib_frac=0.0, breath_db=0.0, f0_method="yin")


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
    y, _ = process(mix, VocalLiveOptions(**OFF), np.random.default_rng(1), log=lambda *a: None,
                   separate=lambda m, log=None: v)
    assert np.array_equal(y, mix)


def test_same_seed_same_output():
    v, _ = _voice([220, 262, 330, 392, 440])
    mix = _mix(v)
    opt = VocalLiveOptions(f0_method="yin")
    sep = lambda m, log=None: v  # noqa: E731
    a, ra = process(mix, opt, np.random.default_rng(3), log=lambda *x: None, separate=sep)
    b, rb = process(mix, opt, np.random.default_rng(3), log=lambda *x: None, separate=sep)
    assert np.array_equal(a, b) and ra == rb
    assert ra["notes"] == 5


def test_yin_tracks_tone():
    v, spans = _voice([220.0])
    f0, voiced = f0_mod.track(v[0], FS, method="yin", log=lambda *a: None)
    s, e = spans[0]
    mid = f0[int(s / FS * 100) + 10:int(e / FS * 100) - 10]
    assert voiced[int(s / FS * 100) + 10:int(e / FS * 100) - 10].mean() > 0.9
    assert abs(1200 * np.log2(np.median(mid) / 220)) < 5


def test_variable_delay_shifts_pitch():
    """음 구간에 +20센트를 걸면 YIN으로 재도 약 +20센트."""
    v, spans = _voice([220.0], dur=1.0)
    n_frames = int(v.shape[1] / FS * 100) + 1
    c = np.zeros(n_frames)
    s, e = (int(x / FS * 100) for x in spans[0])
    c[s:e] = 20.0
    y, _ = pitch.apply(v, c)
    f_a, _ = f0_mod.track(v[0], FS, method="yin", log=lambda *a: None)
    f_b, _ = f0_mod.track(y[0], FS, method="yin", log=lambda *a: None)
    sl = slice(s + 20, e - 20)
    shift = 1200 * np.log2(np.median(f_b[sl]) / np.median(f_a[sl]))
    assert 17 < shift < 23


def test_fractional_read_identity_at_integers():
    x = np.random.default_rng(0).normal(size=(2, 1000))
    assert np.array_equal(pitch.fractional_read(x, np.arange(1000.0)), x)


def test_drift_stays_bounded():
    """긴 음이 계속돼도 지연은 max_drift_ms 근처에 묶이고 무성 구간에서 0으로 돌아간다."""
    nts = [notes_mod.Note(i * 250, i * 250 + 220, 0.0, False) for i in range(20)]
    c, rep = pitch.deviation_curve(nts, 20 * 250 + 300, np.random.default_rng(0), sigma=30.0,
                                   max_drift_ms=30.0)
    d = pitch.delay_from_cents(c, int(len(c) / 100 * FS))
    assert np.max(np.abs(d)) / FS * 1e3 < 45
    assert abs(d[-1]) / FS * 1e3 < 5


def test_vibrato_only_on_high_long_notes():
    nts = [notes_mod.Note(i * 100, i * 100 + 80, p, False) for i, p in enumerate([0, 100, 200, 1000] * 10)]
    c, rep = pitch.deviation_curve(nts, 4000, np.random.default_rng(2), sigma=0.0, vib_frac=1.0)
    assert rep["vibrato_candidates"] == 10 and rep["vibrato_added"] == 10
    for nt in nts:
        seg = c[nt.s:nt.e]
        assert (np.ptp(seg) > 20) == (nt.pitch == 1000)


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
    y, rep = process_vocal(v, opt, np.random.default_rng(0), log=lambda *a: None)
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


def test_moving_delay_has_no_interpolation_sidebands():
    """지연이 계속 변해도 고역 사인에 측대역이 생기지 않아야 한다 (라그랑주 3차 보간은 −37 dB였음)."""
    n = FS * 2
    x = np.sin(2 * np.pi * 9000 * np.arange(n) / FS)[None]
    d = pitch.delay_from_cents(np.full(201, 15.0), n)
    y = pitch.fractional_read(x, np.arange(n) - d)[0][FS // 2:FS // 2 + FS]
    S = np.abs(np.fft.rfft(y * np.blackman(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / FS)
    pk = f[np.argmax(S)]
    assert abs(pk - 9000 * 2 ** (15 / 1200)) < 2
    assert 10 * np.log10(S[np.abs(f - pk) >= 20].sum() / S[np.abs(f - pk) < 20].sum()) < -70


def test_pitch_default_on_for_stem_off_for_separation():
    from arena360.vocal_live import resolve
    o = VocalLiveOptions()
    assert (resolve(o, False).pitch_cents, resolve(o, False).vib_frac) == (0.0, 0.0)
    assert (resolve(o, True).pitch_cents, resolve(o, True).vib_frac) == (15.0, 1 / 3)
    assert resolve(VocalLiveOptions(pitch_cents=5.0), False).pitch_cents == 5.0
