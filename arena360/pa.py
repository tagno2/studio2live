"""1단계 라이브 PA 처리: 스테레오 폭 축소, PA 보이싱 EQ, 버스 컴프레션."""
import numpy as np

from .dsp import apply_sos, one_pole, rbj, undb


def compressor(x, ratio=2.0, below_p90_db=6.0, tau_det=0.03, tau_gain=0.12):
    """스테레오 링크 RMS 버스 컴프레서. 임계값은 곡의 큰 구간(상위 10%) 기준으로 자동 설정."""
    p = one_pole(np.mean(x ** 2, axis=0), tau_det)
    lvl = 10 * np.log10(np.maximum(p, 1e-14))
    active = lvl[lvl > lvl.max() - 50]
    thr = np.percentile(active, 90) - below_p90_db
    gr = np.minimum(0.0, (thr - lvl) * (1 - 1 / ratio))
    gr = one_pole(gr, tau_gain)
    return x * undb(gr)[None, :]


def narrow(x, width):
    """M/S로 스테레오 폭 조절. width=1 원본, 0 모노."""
    m, s = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2 * width
    return np.vstack([m + s, m - s])


def pa_process(mix, width=0.75):
    """스테레오 믹스 (2, N) → PA L/R 메인 행으로 보낼 신호 (2, N)."""
    x = narrow(mix, width)
    x = x / (np.max(np.abs(x)) + 1e-12) * 0.5
    eq = [
        rbj("hp", 28, 0.7),
        rbj("lowshelf", 90, 0.7, 3.5),     # 서브 어레이 바닥감
        rbj("peak", 320, 1.0, -1.5),       # 저중역 정리
        rbj("peak", 3200, 0.9, 1.5),       # 존재감
        rbj("highshelf", 12000, 0.7, -1.0),
    ]
    x = apply_sos(eq, x)
    return compressor(x, ratio=2.0, below_p90_db=6.0)
