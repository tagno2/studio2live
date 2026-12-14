"""5단계 마스터링: -14 LUFS 정규화 + 트루피크 리미터 (-1 dBTP)."""
import numpy as np
import pyloudnorm as pyln
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from .dsp import FS, db, undb

OS = 4  # 트루피크 측정 오버샘플링 배수 (ITU-R BS.1770)


def lufs(x):
    return pyln.Meter(FS).integrated_loudness(np.asarray(x).T)


def true_peak_db(x):
    up = signal.resample_poly(x, OS, 1, axis=-1)
    return float(db(np.max(np.abs(up))))


def _tp_envelope(x):
    """샘플별 트루피크 근사: 4배 오버샘플 절댓값을 원래 샘플 단위로 묶어 최대."""
    up = np.abs(signal.resample_poly(x, OS, 1, axis=-1))
    n = x.shape[-1]
    up = up[:, : n * OS].reshape(x.shape[0], n, OS).max(axis=-1)
    pk = up.max(axis=0)
    return np.maximum(pk, np.concatenate([pk[1:], pk[-1:]]))


def limiter(x, ceiling_db=-1.0, look_ms=8.0):
    """채널 링크 룩어헤드 리미터 (오프라인). 최소값 필터 → 이동평균으로 오버슈트 없이 감쇠."""
    ceil = undb(ceiling_db)
    g = np.minimum(1.0, ceil / np.maximum(_tp_envelope(x), 1e-12))
    L = max(3, int(look_ms * 1e-3 * FS))
    g = minimum_filter1d(g, 2 * L + 1, mode="nearest")
    g = uniform_filter1d(g, L, mode="nearest")
    return x * g[None, :]


def master(x, target_lufs=-14.0, ceiling_dbtp=-1.0, iters=4):
    """라우드니스 정규화와 리미터를 번갈아 적용해 두 기준을 함께 맞춘다."""
    gain_db = target_lufs - lufs(x)
    y = x
    for _ in range(iters):
        ceil = ceiling_dbtp - 0.1
        y = limiter(x * undb(gain_db), ceil)
        for _ in range(3):   # 게인 곡선 보간으로 생긴 미세 트루피크 초과 보정
            tp = true_peak_db(y)
            if tp <= ceiling_dbtp:
                break
            ceil -= tp - ceiling_dbtp + 0.05
            y = limiter(x * undb(gain_db), ceil)
        err = target_lufs - lufs(y)
        if abs(err) < 0.2:
            break
        gain_db += err
    return y
