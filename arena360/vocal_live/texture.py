"""라이브 목소리 질감: 포먼트 EQ + 몸통 EQ. 재합성 없이 이득만 곱한다.

근거 (2026-12-17, Pretender·Same Blue·Stardust·Make Me Wonder 스튜디오/라이브 4쌍):
- 짝지은 음의 F1·F2가 4곡 모두 라이브에서 낮음(평균 약 −70센트), 스펙트럼 중심 −2~−14%
  → "허스키하고 소리 위치가 내려온" 지금 창법(사용자 관찰)과 맞음.
- 보컬 200~500 Hz가 라이브에서 +1.4~2.2 dB (4곡 모두).
청감 매칭(사용자): 측정값 그대로(×1)는 원곡과 구분이 안 되고 ×1~×2 사이가 적절
→ 포먼트 −6% (k = 0.94), 몸통 200~500 Hz +3 dB (body_scale 1.5).
WORLD 재합성은 분리 보컬에서 윙윙·기계음이 나서 쓰지 않는다. 숨 섞임(노이즈 증폭)·포화는
"다른 사람 같다 / 깨진다"는 청감 결과로 뺐다.
"""
import numpy as np
from scipy import signal

from ..dsp import FS


def _stft(x, n_fft, hop):
    _, _, X = signal.stft(x, FS, window="hann", nperseg=n_fft, noverlap=n_fft - hop,
                          boundary="even", padded=True)
    return X


def _istft(X, n_fft, hop, n):
    _, y = signal.istft(X, FS, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
    return y[..., :n]


def formant_gain(mono, k=0.94, n_fft=2048, hop=256, lifter_ms=1.2, max_db=12.0):
    """프레임별 켑스트럼 포락선을 주파수 축으로 k배 늘인(줄인) 포락선과의 차이 = 이득 (자연로그, 빈×프레임).

    k < 1이면 포락선이 아래로 내려간다 (포먼트 낮춤). 배음 위치(음정)는 그대로다.
    이득은 ±max_db로 자르고, 프레임 방향으로 1차 저역 통과해 떨림을 막는다.
    """
    X = _stft(mono, n_fft, hop)
    Lg = np.log(np.abs(X) + 1e-9)
    cep = np.fft.irfft(Lg, axis=0)
    q = int(lifter_ms * 1e-3 * FS)
    cep[q:-q] = 0
    E = np.fft.rfft(cep, axis=0).real[:Lg.shape[0]]
    f = np.arange(E.shape[0], dtype=float)
    src = np.clip(f / k, 0, E.shape[0] - 1)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, E.shape[0] - 1)
    w = (src - i0)[:, None]
    Ew = E[i0] * (1 - w) + E[i1] * w
    G = np.clip(Ew - E, -max_db / 8.686, max_db / 8.686)
    return signal.lfilter([0.3], [1, -0.7], G, axis=1)


def body_gain_db(freqs, scale=1.5):
    """몸통 EQ (dB): 200~500 Hz 중심 316 Hz +2 dB, 80~160 Hz 중심 113 Hz +3 dB, 모두 ×scale."""
    lf = np.log2(np.maximum(freqs, 1.0))
    g = 2.0 * np.exp(-0.5 * ((lf - np.log2(316)) / 0.55) ** 2) \
        + 3.0 * np.exp(-0.5 * ((lf - np.log2(113)) / 0.45) ** 2)
    return scale * g


def apply(vocal, formant_k=0.94, body_scale=1.5, n_fft=2048, hop=256):
    """보컬 (2, N) → 질감 처리한 보컬 (2, N). 이득은 가운데(M) 성분에서 구해 두 채널에 같이 곱한다.

    전체 RMS는 원래 보컬에 맞춘다 (질감만 바꾸고 레벨은 그대로).
    """
    if formant_k == 1.0 and body_scale == 0.0:
        return vocal.copy()
    n = vocal.shape[1]
    X = _stft(vocal, n_fft, hop)                        # (2, 빈, 프레임)
    G = np.zeros(X.shape[1:])
    if formant_k != 1.0:
        G += formant_gain(vocal.mean(axis=0), formant_k, n_fft, hop)
    if body_scale:
        freqs = np.fft.rfftfreq(n_fft, 1 / FS)
        G += (body_gain_db(freqs, body_scale) / 8.686)[:, None]
    y = _istft(X * np.exp(G)[None], n_fft, hop, n)
    r0 = np.sqrt(np.mean(vocal ** 2))
    r1 = np.sqrt(np.mean(y ** 2))
    return y * (r0 / r1) if r1 > 0 else y
