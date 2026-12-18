"""라이브 피치 표현: 음마다 작은 음정 어긋남 + 고음 롱톤 비브라토. 가변 지연(도플러)으로 건다.

근거 (2026-12-17 스튜디오/라이브 4쌍 비교):
- 짝지은 음의 음정 편차(로버스트 표준편차) 라이브 약 19~20센트(3곡), Stardust 9센트(측정 잡음 6~9센트 수준).
  공식 라이브 음원도 피치 보정을 거친 값이라 이 정도가 상한 → 음마다 무작위 오프셋 σ 기본 15센트.
- 고음(곡 안 상위 25%) 400 ms 이상 롱톤의 비브라토 비율 55% → 71%, 깊이 약 ±19센트, 속도 약 7.3 Hz
  → 비브라토가 없는 고음 롱톤 중 약 1/3에 비브라토를 더한다.
- 스쿱(음 시작 아래에서 끌어올림)·끝 처짐은 측정·청감 모두 차이 없음 → 넣지 않는다.

방법: y(t) = x(t − d(t))이면 순간 음정 비 = 1 − d'(t). 원하는 음정 편차 c(t) 센트에 대해
d'(t) = 1 − 2^(c/1200)을 적분한다. 보코더 재합성이 없어 질감이 그대로 남는다 (WORLD는 기계음 문제로 안 씀).
지연이 쌓이면 박자가 밀리므로 |d| ≤ max_drift_ms로 묶는다: 오프셋 부호를 지연이 줄어드는 쪽으로 고르고,
음 사이 무성 구간에서 최대 gap_cents 만큼 음정을 살짝 바꿔 지연을 0으로 되돌린다.
"""
import numpy as np

from ..dsp import FS
from .notes import FR

LN2_1200 = np.log(2) / 1200


def deviation_curve(notes, n_frames, rng, sigma=15.0, vib_frac=1 / 3, vib_depth=19.0, vib_rate=7.3,
                    max_drift_ms=30.0, gap_cents=20.0, ramp_ms=30.0):
    """프레임(10 ms)별 음정 편차(센트)와 보고용 dict."""
    c = np.zeros(n_frames)
    innote = np.zeros(n_frames, bool)
    rep = {"notes": len(notes), "offsets": [], "vibrato_added": 0, "vibrato_candidates": 0}
    if not notes:
        return c, rep
    pitches = np.array([nt.pitch for nt in notes])
    hi = np.percentile(pitches, 75)
    # 음별 오프셋: 지연 누적을 미리 계산해 부호를 고른다
    dmax = max_drift_ms * 1e-3
    d = 0.0
    ramp = max(1, int(round(ramp_ms * 1e-3 * FR)))
    vib = np.zeros(n_frames)
    gap_rate = abs(1 - 2 ** (gap_cents / 1200))           # 무성 구간에서 초당 되돌릴 수 있는 지연 (s/s)
    prev_e = None
    for nt in notes:
        if prev_e is not None:                               # 앞 음과의 무성 구간에서 되돌아갈 양
            back = gap_rate * max(0, nt.s - prev_e) / FR
            d = np.sign(d) * max(0.0, abs(d) - back)
        prev_e = nt.e
        o = float(np.clip(rng.normal(0.0, sigma), -2.5 * sigma, 2.5 * sigma)) if sigma > 0 else 0.0
        dd = (1 - 2 ** (o / 1200)) * nt.dur
        if abs(d + dd) > abs(d - dd) and abs(d + dd) > 0.5 * dmax:
            o, dd = -o, -dd                                  # 지연이 줄어드는 부호로
        if abs(d + dd) > dmax and dd != 0:                   # 그래도 넘치면 오프셋 크기를 줄인다
            room = max(0.0, dmax - abs(d)) if np.sign(dd) == np.sign(d) else dmax + abs(d)
            scale = min(1.0, room / abs(dd))
            o *= scale
            dd *= scale
        d += dd
        rep["offsets"].append(round(o, 1))
        L = nt.e - nt.s
        r = min(ramp, L // 3)
        env = np.ones(L)
        if r > 0:
            w = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
            env[:r] = w
            env[-r:] = w[::-1]
        c[nt.s:nt.e] += o * env
        innote[nt.s:nt.e] = True
        # 고음 롱톤 비브라토
        if nt.pitch >= hi and nt.dur >= 0.4 and not nt.vibrato:
            rep["vibrato_candidates"] += 1
            u = rng.random()
            rate = vib_rate + rng.uniform(-0.3, 0.3)
            phase = rng.uniform(0, 2 * np.pi)
            if u < vib_frac and vib_depth > 0:
                t = np.arange(L) / FR
                ve = np.clip((t - 0.15) / 0.2, 0, 1) * np.clip((nt.dur - t) / 0.05, 0, 1)
                vib[nt.s:nt.e] = vib_depth * ve * np.sin(2 * np.pi * rate * t + phase)
                rep["vibrato_added"] += 1
    c += vib
    # 무성 구간에서 지연 되돌리기 (프레임 단위 예측)
    d = 0.0
    for i in range(n_frames):
        if not innote[i]:
            want = d / 0.1                      # 0.1 s 시상수로 0을 향해
            ci = 1200 * np.log2(max(1e-3, 1 + want))
            c[i] = float(np.clip(ci, -gap_cents, gap_cents))
        d += (1 - 2 ** (c[i] / 1200)) / FR
    rep["final_drift_ms"] = round(d * 1e3, 2)
    return c, rep


def delay_from_cents(c_frames, n):
    """프레임별 센트 → 표본별 지연 d (표본 단위). d[0] = 0."""
    t_s = np.arange(n) / FS
    t_f = np.arange(len(c_frames)) / FR
    c = np.interp(t_s, t_f, c_frames, left=0.0, right=0.0)
    dprime = 1 - np.exp(c * LN2_1200)              # 표본당 지연 변화 (표본)
    d = np.concatenate([[0.0], np.cumsum(dprime[:-1])])
    return d


SINC_TAPS = 32          # 창 씌운 싱크 보간 길이 (짝수)
SINC_BETA = 8.6         # 카이저 창


def fractional_read(x, pos, chunk=1 << 16):
    """x (채널, N)를 실수 위치 pos에서 카이저 창 싱크(32탭)로 읽는다. 정수 위치면 원래 값 그대로.

    처음엔 4점 라그랑주(3차)를 썼는데, 지연이 계속 변하면 소수부가 초당 수백 번 돌면서 고역 진폭이
    그 속도로 흔들려 9 kHz 사인에서 측대역이 −37 dB까지 생겼다 (2026-12-18 사용자 청감 "지직거림").
    싱크 32탭은 같은 조건에서 −90 dB 아래.
    """
    n = x.shape[-1]
    half = SINC_TAPS // 2
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(half, half + 1)])
    ks = np.arange(-half + 1, half + 1)                       # 탭 오프셋
    y = np.empty(x.shape[:-1] + (len(pos),))
    for s0 in range(0, len(pos), chunk):
        p = pos[s0:s0 + chunk]
        i = np.floor(p).astype(np.int64)
        f = p - i
        u = ks[None, :] - f[:, None]                          # (표본, 탭)
        w = np.sinc(u) * _kaiser(u, half)
        w /= w.sum(axis=1, keepdims=True)
        w[f == 0] = (ks == 0)                                 # 정수 위치는 정확히 원래 값 (sinc 반올림 오차 제거)
        idx = np.clip(i[:, None] + ks[None, :] + half, 0, xp.shape[-1] - 1)
        y[..., s0:s0 + chunk] = np.einsum("...st,st->...s", xp[..., idx], w)
    return y


def _kaiser(u, half):
    """연속 카이저 창 (|u| ≤ half)."""
    r = np.clip(u / half, -1, 1)
    return np.i0(SINC_BETA * np.sqrt(1 - r ** 2)) / np.i0(SINC_BETA)


def apply(vocal, c_frames):
    """보컬 (2, N)에 센트 곡선을 가변 지연으로 건다."""
    n = vocal.shape[1]
    if not np.any(c_frames):
        return vocal.copy(), 0.0
    d = delay_from_cents(c_frames, n)
    return fractional_read(vocal, np.arange(n) - d), float(np.max(np.abs(d)) / FS * 1e3)
