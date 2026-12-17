"""3단계 관객: 곡 도입부 환호, 곡 끝 환호·박수를 청취자 주변 360도에 배치하고 공연장 잔향을 입힌다.

확정 결정: 곡 중 떼창·웅성임은 넣지 않는다. 기본은 합성 소리이고, 상업 이용이 확인된
녹음이 있으면 --crowd 로 넣을 수 있다 (저장소에는 녹음 소재를 포함하지 않는다).
"""
import numpy as np
from scipy import signal

from .ambisonics import ORDER, fib_sphere, n_channels, sh
from .dsp import FS, apply_sos, env_curve, rbj


# -- 합성 소재 --------------------------------------------------------------
def synth_cheer(n, rng, voices=7):
    """여러 사람의 '와아' 환호: 피치가 올라가는 하모닉 음성 + 숨소리."""
    t = np.arange(n) / FS
    out = np.zeros(n)
    for _ in range(voices):
        f0 = rng.choice([rng.uniform(180, 330), rng.uniform(380, 750)])
        glide = 1 + rng.uniform(0.05, 0.35) * (1 - np.exp(-t / rng.uniform(0.2, 0.8)))
        vib = 1 + 0.015 * np.sin(2 * np.pi * rng.uniform(4.5, 6.5) * t + rng.uniform(0, 6))
        ph = 2 * np.pi * np.cumsum(f0 * glide * vib) / FS
        v = sum(np.sin(h * ph) / h for h in range(1, 7))
        on = rng.uniform(0, n / FS * 0.3)
        dur = rng.uniform(1.0, 3.5)
        env = np.clip((t - on) / 0.25, 0, 1) * np.exp(-np.clip(t - on - dur, 0, None) / 0.6)
        out += v * env
    out = apply_sos([rbj("peak", 900, 1.0, 6), rbj("peak", 2500, 1.5, 4), rbj("hp", 150), rbj("lp", 5000)], out)
    breath = apply_sos([rbj("hp", 800), rbj("lp", 6000)], rng.standard_normal(n)) * 0.15 * np.std(out)
    return out + breath


def synth_applause(n, rng, rate=180.0, bright=1.0):
    """박수: 포아송 타이밍의 짧은 잡음 버스트."""
    imp = np.zeros(n)
    k = rng.poisson(rate * n / FS)
    np.add.at(imp, rng.integers(0, n, k), rng.lognormal(0, 0.5, k))
    kl = int(0.012 * FS)
    tk = np.arange(kl) / FS
    kern = rng.standard_normal(kl) * np.exp(-tk / rng.uniform(0.002, 0.005))
    kern = apply_sos([rbj("peak", rng.uniform(900, 2200) * bright, 1.2, 8), rbj("hp", 400)], kern)
    return signal.oaconvolve(imp, kern)[:n]


def crowd_layout(n, rng):
    """관객 군집 n개의 방향과 이득. 무대 방향(정면 ±28°)은 관객이 적다."""
    az = np.linspace(-np.pi, np.pi, n, endpoint=False) + rng.uniform(-0.12, 0.12, n)
    el = np.deg2rad(rng.uniform(-12, 28, n))
    gain = np.ones(n)
    gain[np.abs(np.angle(np.exp(1j * az))) < np.deg2rad(28)] = 0.35
    gain[rng.choice(n, 3, replace=False)] *= 2.2   # 가까운 관객 몇 무리
    return az, el, gain


# -- 구간 구성 --------------------------------------------------------------
def _segment_envs(kind, n, s_rel):
    """kind='intro': s_rel = 곡 시작 시점(구간 기준 초). kind='outro': s_rel = 곡 끝 시점."""
    dur = n / FS
    if kind == "intro":
        cheer = env_curve(n, [(0, 0.0), (0.6, 0.55), (max(s_rel - 1.0, 0.7), 1.0), (s_rel + 0.5, 0.6),
                              (s_rel + 2.5, 0.0), (dur, 0.0)])
        clap = env_curve(n, [(0, 0.2), (max(s_rel - 1.0, 0.5), 0.6), (s_rel + 1.5, 0.0), (dur, 0.0)])
    else:
        cheer = env_curve(n, [(0, 0.0), (s_rel + 0.3, 0.0), (s_rel + 1.0, 1.0), (s_rel + 3.5, 0.8),
                              (max(dur - 1.0, s_rel + 3.6), 0.15), (dur, 0.0)])
        clap = env_curve(n, [(0, 0.0), (s_rel + 0.4, 0.0), (s_rel + 1.2, 1.0),
                             (max(dur - 1.5, s_rel + 1.3), 0.6), (dur, 0.0)])
    return cheer, clap


def _synth_segment(kind, n, s_rel, order, rng, n_clusters=24):
    az, el, gain = crowd_layout(n_clusters, rng)
    Y = sh(order, az, el)
    cheer_env, clap_env = _segment_envs(kind, n, s_rel)
    out = np.zeros((n_channels(order), n))
    for i in range(n_clusters):
        sig = synth_cheer(n, rng) * cheer_env / 3.0
        sig += synth_applause(n, rng, bright=1.3 if gain[i] > 1 else 1.0) * clap_env * 0.5
        out += np.outer(Y[i], sig * gain[i])
    return out


def _recorded_segment(kind, n, s_rel, order, rec):
    """스테레오/모노 녹음 → 좌 ±50°/±130° 4방향 배치 (시간 오프셋으로 비상관화)."""
    cheer_env, clap_env = _segment_envs(kind, n, s_rel)
    env = np.maximum(cheer_env, clap_env)
    reps = int(np.ceil((n + FS) / rec.shape[1]))
    r = np.tile(rec, (1, reps))
    out = np.zeros((n_channels(order), n))
    l, rr = r[0], r[-1]
    for src, a, off in ((l, 50, 0), (l, 130, int(0.37 * FS)), (rr, -50, 0), (rr, -130, int(0.53 * FS))):
        out += np.outer(sh(order, np.deg2rad(a), 0)[0], src[off: off + n] * env)
    return out


def diffuse_tail(rt, rng, order=ORDER, start=0, n_dirs=64):
    """64방향 독립 잡음 × 지수 감쇠(RT60 = rt) → 앰비소닉 확산 잔향 (C, T). 레벨 미정규화."""
    T = start + int(rt * 1.2 * FS)
    az, el = fib_sphere(n_dirs)
    Y = sh(order, az, el)                            # (K, C)
    t = np.arange(T - start) / FS
    env = np.exp(-6.91 * t / rt) * (1 - np.exp(-t / 0.06))
    noise = rng.standard_normal((n_dirs, T - start)).astype(np.float32) * env[None, :].astype(np.float32)
    out = np.zeros((Y.shape[1], T))
    out[:, start:] = Y.T @ noise
    return out


def build_crowd(total, song_start, song_end, rt, rng, recording=None, order=ORDER):
    """관객 구간 목록 [(시작 샘플, 앰비소닉 (C, n))]. 공연장 확산 잔향(RT60 = rt, 아레나 대역 중앙값) 포함,
    레벨 미정규화."""
    intro_end = min(total, song_start + int(3.0 * FS))
    segs = [("intro", 0, intro_end, song_start / FS),
            ("outro", song_end, total, 0.0)]
    tail = diffuse_tail(rt, rng, order, start=int(0.02 * FS))
    tail /= np.sqrt(np.sum(tail[0] ** 2)) + 1e-12
    tail = apply_sos([rbj("lp", 6000), rbj("hp", 80)], tail)
    out = []
    for kind, a, b, s_rel in segs:
        n = b - a
        if n < FS // 2:
            continue
        if recording is not None:
            seg = _recorded_segment(kind, n, s_rel, order, recording)
        else:
            seg = _synth_segment(kind, n, s_rel, order, rng)
        # 관객 소리도 같은 공연장 잔향을 받는다 (W 성분을 확산 잔향으로)
        wet = signal.oaconvolve(seg[0][None, :], tail, axes=1)[:, : min(n + tail.shape[1], total - a)]
        full = np.zeros_like(wet)
        full[:, :n] = seg
        out.append((a, full + wet * 0.9))
    return out
