"""앰비소닉 (AmbiX: ACN 채널 순서, SN3D 정규화).

좌표계(청취자 기준): x = 정면(무대), y = 왼쪽, z = 위. 방위각은 왼쪽이 +.
"""
from math import factorial

import numpy as np
from scipy import special

ORDER = 3   # 내부 처리 차수 (확정 결정: 3차, 16채널)


def n_channels(order=ORDER):
    return (order + 1) ** 2


def _legendre_table(order, x):
    """Condon-Shortley 위상 없는 연관 르장드르 함수 P[n][m](x)."""
    P = {}
    s = np.sqrt(np.maximum(0.0, 1 - x * x))
    for m in range(order + 1):
        # P_m^m = (2m-1)!! * (1-x^2)^(m/2)
        pmm = np.ones_like(x)
        for k in range(1, m + 1):
            pmm = pmm * (2 * k - 1) * s
        P[(m, m)] = pmm
        if m + 1 <= order:
            P[(m + 1, m)] = x * (2 * m + 1) * pmm
        for n in range(m + 2, order + 1):
            P[(n, m)] = ((2 * n - 1) * x * P[(n - 1, m)] - (n + m - 1) * P[(n - 2, m)]) / (n - m)
    return P


def sh(order, az, el):
    """실수 구면조화함수 (ACN, SN3D). az/el 라디안. 반환 (방향 수, (N+1)^2)."""
    az = np.atleast_1d(np.asarray(az, float))
    el = np.atleast_1d(np.asarray(el, float))
    P = _legendre_table(order, np.sin(el))
    out = np.zeros((az.size, n_channels(order)))
    for n in range(order + 1):
        for m in range(-n, n + 1):
            am = abs(m)
            norm = np.sqrt((2 - (m == 0)) * factorial(n - am) / factorial(n + am))
            trig = np.cos(m * az) if m >= 0 else np.sin(am * az)
            out[:, n * n + n + m] = norm * P[(n, am)] * trig
    return out


def fib_sphere(n):
    """구면 위 거의 균일한 n개 방향 (피보나치 격자). 반환 az, el."""
    i = np.arange(n) + 0.5
    el = np.arcsin(1 - 2 * i / n)
    az = np.mod(np.pi * (1 + 5 ** 0.5) * i, 2 * np.pi)
    return az, el


def max_re_weights(order=ORDER):
    """max-rE 차수별 가중치 (채널별로 펼친 길이 (N+1)^2)."""
    x = np.cos(np.deg2rad(137.9) / (order + 1.51))
    w = np.array([special.eval_legendre(n, x) for n in range(order + 1)])
    return np.concatenate([[w[n]] * (2 * n + 1) for n in range(order + 1)])
