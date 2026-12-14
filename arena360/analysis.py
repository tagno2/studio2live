"""검증 지표: Schroeder 적분 기반 RT60(T30)/EDT, C80, 양이 상관(IACC 근사)."""
import numpy as np
from scipy import signal

from .dsp import FS


def octave_band(x, fc):
    sos = signal.butter(4, [fc / np.sqrt(2), fc * np.sqrt(2)], btype="band", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x)


def schroeder_db(h):
    e = np.cumsum(h[::-1] ** 2)[::-1]
    return 10 * np.log10(np.maximum(e / e[0], 1e-30))


def decay_time(h, fc, lo=-5.0, hi=-35.0):
    """옥타브 대역 감쇠 시간 (s). 기본 T30 (-5→-35 dB 기울기 ×2). EDT는 lo=0, hi=-10."""
    d = schroeder_db(octave_band(h, fc))
    i0 = np.argmax(d <= lo)
    i1 = np.argmax(d <= hi)
    t = np.arange(i0, i1) / FS
    slope = np.polyfit(t, d[i0:i1], 1)[0]
    return -60.0 / slope


def c80(h, fc=None):
    """명료도 C80 (dB). 직접음 도달 시점 기준 80 ms 전후 에너지 비."""
    x = octave_band(h, fc) if fc else h
    t0 = int(np.argmax(np.abs(h) > np.max(np.abs(h)) * 0.1))
    k = t0 + int(0.08 * FS)
    return 10 * np.log10(np.sum(x[t0:k] ** 2) / np.sum(x[k:] ** 2))


def iacc(lr):
    """바이노럴 (2, N)의 ±1 ms 정규화 상호상관 최대값."""
    l, r = lr
    lag = int(0.001 * FS)
    full = signal.correlate(l, r, mode="full", method="fft")
    mid = len(r) - 1
    return float(np.max(np.abs(full[mid - lag: mid + lag + 1])) / np.sqrt(np.sum(l ** 2) * np.sum(r ** 2)))
