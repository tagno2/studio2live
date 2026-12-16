"""4단계 바이노럴 렌더링: 3차 앰비소닉 → HRTF → 헤드폰 스테레오.

HRTF 선택 (`hrtf` 인자, CLI `--hrtf`):
  * "ku100" (기본): Neumann KU100 더미헤드 실측 HRTF (TH Köln, CC BY 3.0, hrtf.py) + MagLS 디코딩.
    파일을 못 구하면 경고를 남기고 "sphere"로 대신한다.
  * "sphere": 외부 데이터가 필요 없는 구형 머리 모델(Brown & Duda 1998 구조 모델) + 가상 스피커 pinv/max-rE.
  * SOFA 파일 경로: 그 HRTF + MagLS.

MagLS (Schörkhuber, Zaunschirm, Höldrich 2018): 3차 앰비소닉은 약 2 kHz 위에서 귀 사이 위상을
재현할 수 없으므로, 그 위에서는 HRTF 크기만 최소제곱으로 맞추고 위상은 아래 주파수에서 이어 붙인다.
고역 음색과 정위가 일반 최소제곱 디코딩보다 좋다. 모든 HRTF는 확산음장 등화(헤드폰 재생용)한다.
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


def _window(h, n):
    win = np.ones(n)
    win[n // 2:] = np.hanning(n)[n // 2:]
    return h * win


def _diffuse_eq(H, floor_db=-30.0):
    """방향 평균 세기로 나눈 확산음장 등화 (헤드폰 재생용). H (M, 2, F)."""
    dfe = np.sqrt(np.mean(np.abs(H) ** 2, axis=0))
    dfe = uniform_filter1d(dfe, 9, axis=-1)
    dfe = np.maximum(dfe, dfe.max() * 10 ** (floor_db / 20))
    return H / dfe[None]


MAGLS_SHIFT = 64     # MagLS 필터 앞에 넣는 공통 지연 (표본). 아래 설명 참고


def magls_filters(hrir, az, el, fs, order=ORDER, n=HRIR_LEN, f_cut=None, trans_oct=1.0):
    """HRIR 집합 → MagLS 앰비소닉 바이노럴 필터 (C, 2, n).

    hrir (M, 2, K) 방향별 HRIR, az/el 라디안 (청취자 좌표), fs 표본율. f_cut 기본 = N·c / (2π·8.75 cm).
    trans_oct: f_cut을 가운데 둔 전환 폭 (옥타브). 이 구간에서 최소제곱 해와 MagLS 해를 코사인으로 섞는다.
        칼같이 바꾸면 전환점 근처 방향별 오차가 커진다 (PA 방향 최대 3.8 → 2.1 dB).
    최소제곱 해는 비인과(음의 시간) 성분이 있어 irfft 결과 끝에 감긴다 (KU100에서 에너지의 약 35%).
    그대로 창을 씌우면 그 성분이 잘려 1~1.6 kHz가 +4 dB, 3~6 kHz가 -3 dB로 뒤틀리므로
    (2026-12-16 보컬이 먹먹하다는 피드백의 주원인), 창을 씌우기 전에 MAGLS_SHIFT만큼 지연시켜 인과로 만든다.
    """
    hrir = np.asarray(hrir, float)
    if abs(fs - FS) > 0.5:
        from fractions import Fraction
        fr = Fraction(int(round(FS)), int(round(fs))).limit_denominator(1000)
        hrir = signal.resample_poly(hrir, fr.numerator, fr.denominator, axis=-1)
    if hrir.shape[-1] > n:
        hrir = hrir[..., :n]
    H = np.fft.rfft(hrir, n, axis=-1)                              # (M, 2, F)
    H = _diffuse_eq(H)
    Y = sh(order, az, el)                                          # (M, C)
    P = np.linalg.pinv(Y)                                          # (C, M)
    f = np.fft.rfftfreq(n, 1 / FS)
    f_cut = f_cut or order * C_SOUND / (2 * np.pi * 0.0875)
    lo, hi = f_cut / 2 ** (trans_oct / 2), f_cut * 2 ** (trans_oct / 2)
    F = np.zeros((Y.shape[1], 2, len(f)), complex)
    for k in range(len(f)):
        ls = P @ H[:, :, k]
        if f[k] <= lo or k == 0:
            F[:, :, k] = ls
            continue
        phase = np.angle(Y @ F[:, :, k - 1])                       # 아래 주파수 결과의 위상을 잇는다
        mag = P @ (np.abs(H[:, :, k]) * np.exp(1j * phase))
        a = 1.0 if f[k] >= hi else 0.5 - 0.5 * np.cos(np.pi * np.log2(f[k] / lo) / np.log2(hi / lo))
        F[:, :, k] = (1 - a) * ls + a * mag
    h = np.roll(np.fft.irfft(F, n, axis=-1), MAGLS_SHIFT, axis=-1)
    return _window(h, n)


def _sphere_decoder(order, n):
    """구형 머리 HRTF로 가상 스피커 pinv 디코딩 + max-rE + 확산음장 등화."""
    n_spk = max(50, 4 * (order + 1) ** 2)
    az, el = fib_sphere(n_spk)
    Y = sh(order, az, el)                                         # (L, C)
    D = np.linalg.pinv(Y.T) * max_re_weights(order)[None, :]      # (L, C)
    Hs = np.array([sphere_hrir(a, e, n) for a, e in zip(az, el)])  # (L, 2, F)
    dfe = np.sqrt(np.mean(np.abs(Hs) ** 2, axis=0))
    dfe = uniform_filter1d(dfe, 9, axis=-1)
    Hs = Hs / dfe[None]
    F = np.einsum("lc,lef->cef", D, Hs)
    return _window(np.fft.irfft(F, n, axis=-1), n)


@lru_cache(maxsize=4)
def _cached(order, n, key):
    if key == "sphere":
        return _sphere_decoder(order, n)
    from .hrtf import load_sofa
    ir, az, el, fs = load_sofa(key)
    return magls_filters(ir, az, el, fs, order, n)


def resolve(hrtf="ku100", log=None):
    """HRTF 이름·경로 → 실제로 쓸 것 ("sphere" 또는 SOFA 파일 경로 문자열)."""
    if hrtf in (None, "sphere"):
        return "sphere"
    if hrtf == "ku100":
        from .hrtf import KU100_CREDIT, ku100_path
        p = ku100_path(download=True, log=log)
        if p is None:
            if log:
                log("[HRTF] KU100 파일이 없어 구형 머리 모델로 대신한다")
            return "sphere"
        if log:
            log(f"[HRTF] {KU100_CREDIT}")
        return str(p)
    from pathlib import Path
    if not Path(hrtf).is_file():
        raise FileNotFoundError(f"HRTF 파일이 없음: {hrtf}")
    return str(hrtf)


@lru_cache(maxsize=4)
def _hrir_set(n, key):
    """확산음장 등화한 SOFA HRIR 집합 (M, 2, n) 시간 영역과 방향. MagLS 디코더와 같은 지연·창을 쓴다."""
    from .hrtf import load_sofa
    ir, az, el, fs = load_sofa(key)
    if abs(fs - FS) > 0.5:
        from fractions import Fraction
        fr = Fraction(int(round(FS)), int(round(fs))).limit_denominator(1000)
        ir = signal.resample_poly(ir, fr.numerator, fr.denominator, axis=-1)
    H = _diffuse_eq(np.fft.rfft(ir[..., :n], n, axis=-1))
    h = np.roll(np.fft.irfft(H, n, axis=-1), MAGLS_SHIFT, axis=-1)
    return _window(h, n), np.asarray(az, float), np.asarray(el, float)


@lru_cache(maxsize=2)
def _sphere_dfe(n):
    """구형 머리 디코더와 같은 가상 스피커 격자의 확산음장 크기 (2, F)."""
    az, el = fib_sphere(max(50, 4 * (ORDER + 1) ** 2))
    H = np.array([sphere_hrir(a, e, n) for a, e in zip(az, el)])
    return uniform_filter1d(np.sqrt(np.mean(np.abs(H) ** 2, axis=0)), 9, axis=-1)


def direct_hrir(az, el, hrtf="sphere", n=HRIR_LEN):
    """방향 (az, el 라디안)의 HRIR (2, n). SOFA는 측정 격자에서 가장 가까운 방향. 디코더와 같은 등화·지연."""
    if hrtf in (None, "sphere"):
        return _window(np.fft.irfft(sphere_hrir(az, el, n) / _sphere_dfe(n), n, axis=-1), n)
    h, A, E = _hrir_set(n, str(hrtf))
    u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    U = np.c_[np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)]
    return h[int(np.argmax(U @ u))]


def render_direct(p, az, el, hrtf="sphere", n=HRIR_LEN):
    """무지향 압력 IR p (T,)를 방향 (az, el)의 HRIR로 바이노럴화 → (2, T + n - 1). decode()와 길이가 같다."""
    return signal.oaconvolve(np.asarray(p, float)[None, :], direct_hrir(az, el, hrtf, n), axes=1)


def decoder(order=ORDER, n=HRIR_LEN, hrtf="sphere"):
    """앰비소닉 채널별 바이노럴 필터 (C, 2, n). hrtf: resolve()가 돌려준 값 ("sphere" 또는 SOFA 경로)."""
    return _cached(order, n, "sphere" if hrtf in (None, "sphere") else str(hrtf))


def decode(ambi, order=ORDER, hrtf="sphere"):
    """앰비소닉 (C, N) → 바이노럴 (2, N + HRIR_LEN - 1). hrtf는 resolve()로 정한 값."""
    h = decoder(order, hrtf=hrtf)
    out = np.zeros((2, ambi.shape[1] + h.shape[-1] - 1))
    for c in range(ambi.shape[0]):
        out += signal.oaconvolve(ambi[c][None, :], h[c], axes=1)
    return out
