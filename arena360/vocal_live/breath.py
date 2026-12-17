"""들리는 숨소리: 원래 있는 숨만 키운다. 빈 곳에 숨을 새로 넣지 않는다 (2026-12-17 사용자 결정).

숨 후보 = 음과 음 사이 무성 구간(0.12~1.2 s) 안에서, 보컬 스템 레벨이 곡 보컬 상위 레벨 대비
-45 ~ -12 dB이고 1 kHz 위 에너지 비중이 큰(노이즈성) 부분. 후보 구간에 breath_db만큼 이득을 주고
20 ms 코사인으로 페이드한다. 숨 크기의 라이브 차이는 측정이 불확실해서 기본은 작게(+2 dB).
"""
import numpy as np

from ..dsp import FS
from .notes import FR


def breath_mask(vocal, notes, n_frames, gap=(0.12, 1.2), lo_db=-45.0, hi_db=-12.0, hf_ratio=0.5):
    mono = vocal.mean(axis=0)
    hop = int(FS / FR)
    nfr = min(n_frames, len(mono) // hop)
    fr = mono[:nfr * hop].reshape(nfr, hop)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    spec = np.abs(np.fft.rfft(fr * np.hanning(hop), axis=1)) ** 2
    f = np.fft.rfftfreq(hop, 1 / FS)
    hf = spec[:, f >= 1000].sum(1) / (spec.sum(1) + 1e-20)
    ref = np.percentile(db, 95)
    m = np.zeros(n_frames, bool)
    for a, b in zip(notes[:-1], notes[1:]):
        g0, g1 = a.e, b.s
        if not gap[0] <= (g1 - g0) / FR <= gap[1]:
            continue
        g1 = min(g1, nfr)
        sel = np.arange(g0, g1)
        ok = (db[sel] > ref + lo_db) & (db[sel] < ref + hi_db) & (hf[sel] > hf_ratio)
        m[sel[ok]] = True
    return m


def apply(vocal, mask, breath_db=2.0):
    if breath_db == 0 or not mask.any():
        return vocal.copy(), 0.0
    n = vocal.shape[1]
    t_s = np.arange(n) / FS
    g = np.interp(t_s, np.arange(len(mask)) / FR, mask.astype(float), left=0, right=0)
    k = int(0.02 * FS)
    win = np.hanning(2 * k + 1)
    g = np.convolve(g, win / win.sum(), mode="same")
    gain = 10 ** (breath_db * np.clip(g, 0, 1) / 20)
    return vocal * gain, float(mask.sum() / FR)
