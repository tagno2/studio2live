"""공통 DSP 도구: 바이쿼드 필터, 엔벌로프, wav 입출력."""
from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal

FS = 48000          # 내부 처리·출력 샘플레이트
C_SOUND = 343.0     # 음속 (m/s, 20°C)


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def undb(x):
    return 10 ** (np.asarray(x, float) / 20.0)


def rbj(kind, f0, q=0.707, gain_db=0.0, fs=FS):
    """RBJ Audio EQ Cookbook 바이쿼드 → sos 한 줄 (1, 6)."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    if kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == "lowshelf":
        sa = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa)]
        a = [(A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa]
    elif kind == "highshelf":
        sa = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)]
        a = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa]
    elif kind == "hp":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "lp":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    else:
        raise ValueError(kind)
    b, a = np.array(b) / a[0], np.array(a) / a[0]
    return np.hstack([b, a])[None, :]


def apply_sos(sos_list, x):
    return signal.sosfilt(np.vstack(sos_list), x, axis=-1)


def one_pole(x, tau, fs=FS):
    """1차 저역 스무딩 (시정수 tau 초)."""
    a = np.exp(-1.0 / (tau * fs))
    return signal.lfilter([1 - a], [1, -a], x, axis=-1)


def env_curve(n, points, fs=FS):
    """[(초, 값), ...] 선형 보간 엔벌로프."""
    ts = np.array([p[0] for p in points], float) * fs
    vs = np.array([p[1] for p in points], float)
    return np.interp(np.arange(n), ts, vs)


def load_stereo(path):
    """wav → (2, N) float64, 48 kHz. 모노는 복제, 3채널 이상은 거부."""
    x, fs = sf.read(path, always_2d=True, dtype="float64")
    x = x.T
    if x.shape[0] == 1:
        x = np.vstack([x, x])
    elif x.shape[0] != 2:
        raise ValueError(f"스테레오 믹스만 받습니다 (입력 {x.shape[0]}채널): {path}")
    if fs != FS:
        g = gcd(fs, FS)
        x = signal.resample_poly(x, FS // g, fs // g, axis=-1)
    return x


def load_any(path):
    """wav → (C, N) float64, 48 kHz (채널 수 그대로)."""
    x, fs = sf.read(path, always_2d=True, dtype="float64")
    x = x.T
    if fs != FS:
        g = gcd(fs, FS)
        x = signal.resample_poly(x, FS // g, fs // g, axis=-1)
    return x


def write_wav(path, x):
    """(2, N) → 48 kHz / 24bit wav."""
    sf.write(path, np.asarray(x).T, FS, subtype="PCM_24")
