"""4단계 바이노럴 렌더링: 3차 앰비소닉 → 가상 스피커 → HRTF → 헤드폰 스테레오.

현재 HRTF는 외부 데이터가 필요 없는 구형 머리 모델(Brown & Duda 1998 구조 모델)이다.
계획상 최종 선택은 공개 SOFA HRTF(SADIE II 더미헤드) + MagLS 디코딩이며 아직 구현하지 않았다.
"""
from functools import lru_cache

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from .ambisonics import ORDER, fib_sphere, max_re_weights, sh
from .dsp import C_SOUND, FS

HRIR_LEN = 512


def sphere_hrir(az, el, n=HRIR_LEN, head_r=0.0875):
    """구형 머리 HRTF 주파수 응답 (2, n//2+1): 머리 그림자 + Woodworth ITD + 간단한 귓바퀴 반사."""
    f = np.fft.rfftfreq(n, 1 / FS)
    w = 2 * np.pi * f
    w0 = C_SOUND / head_r
    u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    H = []
    for ear in (np.array([0, 1.0, 0]), np.array([0, -1.0, 0])):   # 왼귀(+y), 오른귀(-y)
        th = np.arccos(np.clip(u @ ear, -1, 1))                   # 귀 축과 음원 사이 각
        alpha = 1.05 + 0.95 * np.cos(np.rad2deg(th) / 150 * np.pi)
        shadow = (1 + 1j * alpha * w / (2 * w0)) / (1 + 1j * w / (2 * w0))
        itd = (-np.cos(th) if th < np.pi / 2 else (th - np.pi / 2)) * head_r / C_SOUND + head_r / C_SOUND
        delay = 64 / FS + itd
        pinna = np.ones_like(w, dtype=complex)
        for rho, A, B, D in ((0.5, 1, 2, 1.0), (-0.5, 5, 4, 0.5), (0.4, 5, 7, 0.5), (-0.2, 5, 11, 0.5), (0.15, 5, 13, 0.5)):
            tau = (A * np.cos(az / 2) * np.sin(D * (np.pi / 2 - el)) + B) / 44100.0
            pinna += rho * 0.6 * np.exp(-1j * w * abs(tau))
        H.append(shadow * pinna * np.exp(-1j * w * delay))
    return np.array(H)


@lru_cache(maxsize=4)
def decoder(order=ORDER, n=HRIR_LEN):
    """앰비소닉 채널별 바이노럴 필터 (C, 2, n). 가상 스피커 pinv 디코딩 + max-rE + 확산음장 등화."""
    n_spk = max(50, 4 * (order + 1) ** 2)
    az, el = fib_sphere(n_spk)
    Y = sh(order, az, el)                                         # (L, C)
    D = np.linalg.pinv(Y.T) * max_re_weights(order)[None, :]      # (L, C)
    Hs = np.array([sphere_hrir(a, e, n) for a, e in zip(az, el)])  # (L, 2, F)
    dfe = np.sqrt(np.mean(np.abs(Hs) ** 2, axis=0))
    dfe = uniform_filter1d(dfe, 9, axis=-1)
    Hs = Hs / dfe[None]
    F = np.einsum("lc,lef->cef", D, Hs)
    h = np.fft.irfft(F, n, axis=-1)
    win = np.ones(n)
    win[n // 2:] = np.hanning(n)[n // 2:]
    return h * win


def decode(ambi, order=ORDER):
    """앰비소닉 (C, N) → 바이노럴 (2, N + HRIR_LEN - 1)."""
    h = decoder(order)
    out = np.zeros((2, ambi.shape[1] + h.shape[-1] - 1))
    for c in range(ambi.shape[0]):
        out += signal.oaconvolve(ambi[c][None, :], h[c], axes=1)
    return out
