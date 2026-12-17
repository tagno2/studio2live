"""1단계 라이브 PA 처리: 곡별 라이브 보이싱(자동), 스테레오 폭, PA 보이싱 EQ, 버스 컴프레션."""
import numpy as np
from scipy import signal

from .dsp import FS, apply_sos, one_pole, rbj, undb

# -- 곡별 라이브 보이싱 (2026-12-17, A안) ------------------------------------------------
# 실제 FOH 엔지니어가 곡마다 보컬을 앞으로 내는 처리(보컬 2~4 kHz 좁게 +2~3 dB, 250~500 Hz 덜기,
# 같은 대역의 기타를 살짝 비켜 주기)를 입력 스테레오 믹스 분석으로 정한다. 보컬·킥·베이스는 가운데(M),
# 좌우로 벌린 기타·키보드·공간감은 좌우 차이(S)에 주로 있다는 점을 쓴다. 규칙 기반 추정이며 아래 상수로 조절한다.
VOICE_BASE_DB = 2.0          # 기본 보컬 존재감 부스트 (M, 3 kHz)
VOICE_MAX_DB = 4.0
PRESENCE_TARGET_DB = -3.0    # M의 (2~4 kHz 평균) - (250 Hz~1 kHz 평균), 1/3옥타브 대역 세기 기준
MASK_TARGET_DB = 6.0         # 2~4 kHz에서 M이 S보다 이만큼 크면 보컬이 기타에 안 묻힌다고 본다
LOWMID_TARGET_DB = 0.0       # M의 (200~400 Hz) - (500 Hz~1 kHz)
LOWMID_BASE_DB = 1.0
GUITAR_CARVE_MAX_DB = 2.0    # S의 3 kHz 비켜 주기 최대


def _band_levels(x, fc):
    f, P = signal.welch(x, FS, nperseg=16384)
    return np.array([10 * np.log10(P[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum() + 1e-20) for c in fc])


def analyze_voicing(mix):
    """입력 믹스 (2, N) → 라이브 보이싱 값 dict (모두 dB, 0 이상): vocal_boost, lowmid_cut, guitar_carve와 근거 지표."""
    M, S = (mix[0] + mix[1]) / 2, (mix[0] - mix[1]) / 2
    fc = 1000 * 2 ** (np.arange(-8, 5) / 3)                 # 160 Hz ~ 4 kHz
    m, s = _band_levels(M, fc), _band_levels(S, fc)
    sel = lambda v, lo, hi: float(v[(fc >= lo * 0.99) & (fc <= hi * 1.01)].mean())
    presence = sel(m, 2000, 4000) - sel(m, 250, 1000)
    mask = sel(m, 2000, 4000) - sel(s, 2000, 4000)
    lowmid = sel(m, 200, 400) - sel(m, 500, 1000)
    boost = VOICE_BASE_DB + 0.5 * (PRESENCE_TARGET_DB - presence) + 0.5 * (MASK_TARGET_DB - mask)
    boost = float(np.clip(boost, 0.0, VOICE_MAX_DB))
    cut = float(np.clip(LOWMID_BASE_DB + 0.5 * (lowmid - LOWMID_TARGET_DB), 0.0, 3.0))
    carve = float(np.clip(0.5 * boost, 0.0, GUITAR_CARVE_MAX_DB)) if mask < MASK_TARGET_DB else 0.0
    return {"vocal_boost": round(boost, 2), "lowmid_cut": round(cut, 2), "guitar_carve": round(carve, 2),
            "presence_db": round(presence, 1), "mask_db": round(mask, 1), "lowmid_db": round(lowmid, 1)}


def apply_voicing(mix, v):
    """보이싱 값 v로 M에 3 kHz 부스트·300 Hz 감쇠, S에 3 kHz 감쇠 (좌우 합 구조는 유지)."""
    M, S = (mix[0] + mix[1]) / 2, (mix[0] - mix[1]) / 2
    M = apply_sos([rbj("peak", 3000, 1.0, v["vocal_boost"]), rbj("peak", 300, 1.0, -v["lowmid_cut"])], M[None, :])[0]
    if v["guitar_carve"] > 0:
        S = apply_sos([rbj("peak", 3000, 1.2, -v["guitar_carve"])], S[None, :])[0]
    return np.vstack([M + S, M - S])


# -- 보컬 연동 다이내믹 보이싱 (2026-12-17, B안) -------------------------------------------
# FOH 엔지니어의 페이더 타기·사이드체인처럼, 보컬이 나올 때만 보컬 대역(M 3 kHz)을 올리고 같은 대역의
# 좌우 기타(S 3 kHz)를 비켜 준다. 간주·솔로에서는 기타가 그대로 살아난다. 저중역 감쇠는 보컬과 무관하므로 고정.
# 보컬 감지: 스테레오 믹스에서 보컬은 가운데(L = R)에 있고 1~4 kHz에 에너지가 몰린다. STFT 칸마다 좌우가
# 얼마나 같은지(가운데 정도)로 가중한 1~4 kHz 에너지가 그 대역 전체 에너지에서 차지하는 비율(가운데 비율)을 잰다.
# 곡 안 백분위로 정규화하면 보컬이 없는 구간까지 절반은 켜지므로(MMW에서 92%) 절대 문턱을 쓴다.
# MMW: 보컬 구간으로 보이는 곳 0.3~0.5, 기타가 좌우를 채우는 간주 0.16~0.21.
# 가운데에 있는 다른 악기(스네어, 키보드, 모노 기타)도 일부 잡히는 규칙 기반 추정이다.
VAD_BAND = (1000.0, 4000.0)
VAD_FRAME = 2048             # 약 43 ms
VAD_HOP = 512                # 약 11 ms
VAD_AVG_S = 0.2              # 비율을 내기 전 에너지를 이 길이로 평균 (음절 사이 끊김 완화)
VAD_FRAC_LO, VAD_FRAC_HI = 0.22, 0.38   # 가운데 비율을 이 사이에서 0 → 1로 잇는다
VAD_SILENCE_DB = 45.0        # 최대보다 이만큼 작은 프레임은 0
VAD_ATTACK_S, VAD_RELEASE_S = 0.05, 0.4   # 켜질 때 빠르게, 꺼질 때 천천히 (컴프레서처럼, 출렁임 방지)
DYNAMIC_BOOST_SCALE = 1.25   # 보컬 구간에만 걸리므로 고정 보이싱보다 조금 더 (최대 VOICE_MAX_DB)


def vocal_activity(mix):
    """입력 믹스 (2, N) → 보컬 활동도 (N,) 0~1. 1~4 kHz 에너지 중 가운데 성분 비율로 정한다."""
    L, R = mix[0], mix[1]
    f, t, XL = signal.stft(L, FS, nperseg=VAD_FRAME, noverlap=VAD_FRAME - VAD_HOP, boundary=None, padded=True)
    _, _, XR = signal.stft(R, FS, nperseg=VAD_FRAME, noverlap=VAD_FRAME - VAD_HOP, boundary=None, padded=True)
    band = (f >= VAD_BAND[0]) & (f <= VAD_BAND[1])
    XL, XR = XL[band], XR[band]
    pm, ps = np.abs(0.5 * (XL + XR)) ** 2, np.abs(0.5 * (XL - XR)) ** 2
    center = pm / (pm + ps + 1e-20)                       # 1 = 완전히 가운데, 0.5 = 무상관, 0 = 역상
    w = np.clip(2.0 * center - 1.0, 0.0, 1.0) ** 2        # 무상관(좌우 기타) 칸은 0
    k = max(1, int(round(VAD_AVG_S * FS / VAD_HOP)))
    box = np.ones(k) / k
    ec = np.convolve(np.sum(pm * w, axis=0), box, "same")
    et = np.convolve(np.sum(pm + ps, axis=0), box, "same")
    frac = ec / (et + 1e-20)
    a = np.clip((frac - VAD_FRAC_LO) / (VAD_FRAC_HI - VAD_FRAC_LO), 0.0, 1.0)
    lvl = 10 * np.log10(et + 1e-20)
    a[lvl < lvl.max() - VAD_SILENCE_DB] = 0.0
    # 어택·릴리스 평활
    dt = VAD_HOP / FS
    ka, kr = np.exp(-dt / VAD_ATTACK_S), np.exp(-dt / VAD_RELEASE_S)
    y = np.zeros_like(a)
    acc = 0.0
    for i, v in enumerate(a):
        kk = ka if v > acc else kr
        acc = kk * acc + (1 - kk) * v
        y[i] = acc
    centers = (np.arange(len(y)) * VAD_HOP + VAD_FRAME / 2).astype(float)
    return np.interp(np.arange(mix.shape[1]), centers, y)


def _bell(x, f0, q):
    """영위상 대역 통과 (중심 이득 1): 시간에 따라 변하는 벨 EQ용. y = x + (G(t) - 1)·bell(x)."""
    sos = signal.butter(1, [f0 / 2 ** (0.5 / q), f0 * 2 ** (0.5 / q)], "bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x)


def apply_dynamic_voicing(mix, v, act):
    """보컬 활동도 act (N,)에 따라 M 3 kHz 부스트·S 3 kHz 감쇠를 시간에 따라 건다. 저중역 감쇠는 고정."""
    M, S = (mix[0] + mix[1]) / 2, (mix[0] - mix[1]) / 2
    M = apply_sos([rbj("peak", 300, 1.0, -v["lowmid_cut"])], M[None, :])[0]
    boost = min(VOICE_MAX_DB, v["vocal_boost"] * DYNAMIC_BOOST_SCALE)
    M = M + (undb(boost * act) - 1.0) * _bell(M, 3000, 1.0)
    if v["guitar_carve"] > 0:
        S = S + (undb(-v["guitar_carve"] * act) - 1.0) * _bell(S, 3000, 1.2)
    return np.vstack([M + S, M - S])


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


def pa_process(mix, width=1.0, voicing="auto", log=None):
    """스테레오 믹스 (2, N) → PA L/R 메인 행으로 보낼 신호 (2, N).

    voicing: "auto" = 곡 분석 + 보컬 연동 다이내믹 보이싱 (기본, B안), "static" = 곡 분석으로 정한 값을
        곡 내내 고정 (A안), "off" = 안 함, dict = 고정 값 직접 지정.
    """
    v = None
    if voicing in ("auto", "static"):
        v = analyze_voicing(mix)
    elif isinstance(voicing, dict):
        v = voicing
    elif voicing not in ("off", None):
        raise ValueError(f"알 수 없는 voicing: {voicing}")
    if v and voicing == "auto":
        act = vocal_activity(mix)
        mix = apply_dynamic_voicing(mix, v, act)
        if log:
            boost = min(VOICE_MAX_DB, v["vocal_boost"] * DYNAMIC_BOOST_SCALE)
            log(f"[보이싱] 보컬 연동: 보컬 구간 {100 * np.mean(act > 0.5):.0f}% | 보컬 3 kHz 최대 {boost:+.1f} dB, "
                f"좌우(기타) 3 kHz 최대 {-v['guitar_carve']:+.1f} dB, 저중역 300 Hz {-v['lowmid_cut']:+.1f} dB (고정)")
    elif v:
        mix = apply_voicing(mix, v)
        if log:
            log(f"[보이싱] 보컬 3 kHz {v['vocal_boost']:+.1f} dB, 저중역 300 Hz {-v['lowmid_cut']:+.1f} dB, "
                f"좌우(기타) 3 kHz {-v['guitar_carve']:+.1f} dB")
    x = narrow(mix, width)
    x = x / (np.max(np.abs(x)) + 1e-12) * 0.5
    eq = [
        rbj("hp", 28, 0.7),
        rbj("lowshelf", 90, 0.7, 3.5),     # 서브 어레이 바닥감
        # 300 Hz 부근 저중역 정리는 곡별 보이싱(lowmid_cut)이 맡는다 (2026-12-17, 고정 -1.5 dB와 이중 감쇠 방지)
        rbj("peak", 3200, 0.9, 1.5),       # 존재감
        rbj("highshelf", 12000, 0.7, -1.0),
    ]
    x = apply_sos(eq, x)
    return compressor(x, ratio=2.0, below_p90_db=6.0)
