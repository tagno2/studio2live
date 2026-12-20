"""보컬 음정 추적 (10 ms 프레임).

기본은 torchcrepe "full" + 결정적 디코더 + WORLD StoneMask 미세 보정 (비교 측정 때 쓴 방법).
torchcrepe 기본 viterbi 디코더는 20센트 칸으로 양자화되고 칸 안에서 무작위로 흔들어서
같은 입력에도 값이 최대 35센트 달라진다 → viterbi 칸 주변 확률 가중 평균으로 바꿨다.
torch가 없으면 numpy YIN으로 대신한다 (정확도는 낮지만 의존성 없음, 테스트용).
"""
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

SR = 16000
HOP = 160            # 10 ms
FMIN, FMAX = 60.0, 1100.0


def _to16k(x, sr):
    g = np.gcd(int(sr), SR)
    return signal.resample_poly(x, SR // g, int(sr) // g).astype(np.float64)


def _frame_db(x):
    n = len(x) // HOP + 1
    xp = np.pad(x, (512, 512))
    fr = np.lib.stride_tricks.sliding_window_view(xp, 1024)[::HOP][:n]
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)


def _crepe(x):
    import torch
    import torchcrepe

    def decoder(logits):
        bins, _ = torchcrepe.decode.viterbi(logits)
        probs = torch.sigmoid(logits)
        cents_axis = 20.0 * torch.arange(360, dtype=torch.float32) + 1997.3794084376191
        idx = (bins[:, None, :] + torch.arange(-4, 5)[None, :, None]).clamp(0, 359)
        p = torch.gather(probs, 1, idx)
        c = cents_axis[idx]
        return bins, 10 * 2 ** (((p * c).sum(1) / p.sum(1)) / 1200)

    torch.manual_seed(0)
    with torch.no_grad():
        f0, per = torchcrepe.predict(torch.tensor(x, dtype=torch.float32)[None], SR, HOP, FMIN, FMAX,
                                     "full", batch_size=2048, decoder=decoder, return_periodicity=True,
                                     device="cpu")
    f0 = f0[0].numpy().astype(np.float64)
    per = median_filter(per[0].numpy().astype(np.float64), 3)
    try:   # StoneMask: 15센트 안쪽 보정만 받아들임
        import pyworld
        t = np.arange(len(f0)) * HOP / SR
        ref = pyworld.stonemask(x, np.ascontiguousarray(f0), t, SR)
        ok = (ref > 0) & (np.abs(1200 * np.log2(np.maximum(ref, 1e-6) / f0)) <= 15)
        f0 = np.where(ok, ref, f0)
    except ImportError:
        pass
    return f0, per


def _yin(x, thresh=0.15):
    """numpy YIN (de Cheveigné 2002). 반환: f0, 주기성(1 − 최소 정규화 차이)."""
    W = 640                                   # 40 ms
    tmin, tmax = int(SR / FMAX), int(SR / FMIN)
    n = len(x) // HOP + 1
    xp = np.pad(x, (W // 2, W // 2 + tmax + 1))
    fr = np.lib.stride_tricks.sliding_window_view(xp, W + tmax + 1)[::HOP][:n]
    f0 = np.zeros(n)
    per = np.zeros(n)
    L = 2 ** int(np.ceil(np.log2(2 * (W + tmax + 1))))
    F = np.fft.rfft(fr, L, axis=1)
    ac = np.fft.irfft(F * np.conj(np.fft.rfft(fr[:, :W], L, axis=1)), L, axis=1)[:, :tmax + 1]
    e = np.cumsum(fr ** 2, axis=1)
    e0 = e[:, W - 1]
    ek = np.stack([e[:, W - 1 + k] - (e[:, k - 1] if k > 0 else 0) for k in range(tmax + 1)], axis=1)
    d = e0[:, None] + ek - 2 * ac
    d[:, 0] = 0
    cm = np.cumsum(d[:, 1:], axis=1) / np.arange(1, tmax + 1)
    dn = np.ones_like(d)
    dn[:, 1:] = d[:, 1:] / np.maximum(cm, 1e-12)
    for i in range(n):
        row = dn[i, tmin:]
        below = np.where(row < thresh)[0]
        if below.size:
            k = below[0]
            while k + 1 < len(row) and row[k + 1] < row[k]:
                k += 1
        else:
            k = int(np.argmin(row))
        tau = k + tmin
        if 1 <= tau < tmax:      # 포물선 보간
            a, b, c = dn[i, tau - 1], dn[i, tau], dn[i, tau + 1]
            den = a - 2 * b + c
            tau = tau + (0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0)
        f0[i] = SR / tau
        per[i] = 1 - min(1.0, dn[i, int(round(tau))] if int(round(tau)) <= tmax else 1.0)
    return f0, median_filter(per, 3)


def track(vocal_mono, sr, method="auto", log=print):
    """모노 보컬 → (f0[Hz], voiced[bool]) 10 ms 프레임. 무성 프레임 f0는 0."""
    x = _to16k(vocal_mono, sr)
    use = method
    if method == "auto":
        try:
            import torchcrepe  # noqa: F401
            use = "crepe"
        except ImportError:
            use = "yin"
    if use == "crepe":
        f0, per = _crepe(x)
        pth = 0.55
    else:
        f0, per = _yin(x)
        pth = 0.8
    log(f"[보컬 음정] {use}, 프레임 {len(f0)}개")
    db = _frame_db(x)[:len(f0)]
    voiced = (per > pth) & (db > np.percentile(db, 95) - 30) & (f0 >= FMIN) & (f0 <= FMAX)
    return np.where(voiced, f0, 0.0), voiced
