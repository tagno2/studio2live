"""2단계 공연장 음향: PA 스피커 → 중앙 좌석의 3차 앰비소닉 임펄스 응답(IR) 시뮬레이션.

실측이 불가하므로 하이브리드 모델을 쓴다.
  * 초기 반사: 직육면체(슈박스) 근사 이미지 소스법, 기본 3차 반사까지
  * 후기 잔향: 64방향 독립 잡음 × 대역별 RT60 지수 감쇠 (확산음장)
  * 대역별 공기 흡음, 거리 감쇠, PA 지향 계수 Q 반영
잔향 레벨은 통계적 음향 이론(직접음 대비 확산음 에너지 16π/(Q·A))으로 맞춘다.
"""
import copy

import numpy as np

from .ambisonics import ORDER, fib_sphere, n_channels, sh
from .dsp import C_SOUND, FS, undb

BANDS = np.array([63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000], float)
I500 = 3  # BANDS에서 500 Hz 위치

# KSPO돔급 15,000석 실내 아레나 근사값. 실측치가 아니며 --venue JSON으로 덮어쓸 수 있다.
DEFAULT_VENUE = {
    "name": "Arena 15k (KSPO Dome class, approx.)",
    # 직육면체 근사 (m): x = 무대→후면, y = 좌우, z = 높이
    "room": [110.0, 90.0, 28.0],
    # 만석 기준 대역별 RT60 형태 (s). 실제 값은 500 Hz가 --rt60(기본 2.0 s)이 되도록 비례 조정한다.
    # 근거: 국내 대형 체육관 문헌(만석 추정 2.7 s @500 Hz) + 콘서트용 흡음 가정 → 목표 2.0~2.7 s
    "rt60_shape": [3.0, 2.8, 2.4, 2.1, 2.0, 1.8, 1.5, 1.1, 0.8],
    # 공기 흡음 (dB/m, 20°C / 50%RH 근사)
    "air_db_per_m": [0.0001, 0.0004, 0.0011, 0.0019, 0.0037, 0.0097, 0.0328, 0.117, 0.30],
    # 라인어레이 PA 지향 계수 Q (저역은 거의 무지향)
    "pa_q": [1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 20.0],
    # 방 좌표 (m). 무대는 x가 작은 쪽
    "pa_left": [12.0, 31.0, 16.0],
    "pa_right": [12.0, 59.0, 16.0],
    # 청취 위치: 플로어 중앙 1석 고정 (확정 결정)
    "seat": [48.0, 45.0, 1.2],
}


def band_weights(f):
    """로그 주파수 레이즈드 코사인 크로스오버. 모든 대역 합이 정확히 1."""
    lf = np.log2(np.maximum(f, 1.0))
    lc = np.log2(BANDS)
    W = np.zeros((len(BANDS), f.size))
    for b in range(len(BANDS)):
        w = np.zeros_like(f)
        if b == 0:
            w[lf <= lc[0]] = 1
        else:
            m = (lf > lc[b - 1]) & (lf <= lc[b])
            w[m] = 0.5 - 0.5 * np.cos(np.pi * (lf[m] - lc[b - 1]) / (lc[b] - lc[b - 1]))
        if b == len(BANDS) - 1:
            w[lf > lc[b]] = 1
        else:
            m = (lf > lc[b]) & (lf <= lc[b + 1])
            w[m] = 0.5 + 0.5 * np.cos(np.pi * (lf[m] - lc[b]) / (lc[b + 1] - lc[b]))
        W[b] = w
    return W


def load_venue(overrides=None):
    cfg = copy.deepcopy(DEFAULT_VENUE)
    if overrides:
        cfg.update(overrides)
    return cfg


class Venue:
    def __init__(self, cfg, rt60_500=2.0, order=ORDER):
        self.cfg = cfg
        self.order = order
        self.dim = np.array(cfg["room"], float)
        self.V = float(np.prod(self.dim))
        Lx, Ly, Lz = self.dim
        self.S = 2 * (Lx * Ly + Lx * Lz + Ly * Lz)
        shape = np.array(cfg["rt60_shape"], float)
        self.rt = shape * (rt60_500 / shape[I500])
        self.air = np.array(cfg["air_db_per_m"], float)
        # Sabine 역산: 평균 흡음률 → 벽면 반사 계수, 등가 흡음 면적 A
        alpha = np.clip(0.161 * self.V / (self.rt * self.S), 0.02, 0.98)
        self.beta = np.sqrt(1 - alpha)
        self.A = 0.161 * self.V / self.rt
        self.listener = np.array(cfg["seat"], float)
        self.ir_len = int((np.max(self.rt) * 1.15 + np.linalg.norm(self.dim) / C_SOUND) * FS)
        f = np.fft.rfftfreq(self.ir_len, 1 / FS)
        self.band_w = band_weights(f)
        # 대역 필터를 거친 단위 임펄스의 에너지 (잔향 레벨 정규화용)
        self.band_e = np.array([np.sum(np.fft.irfft(w, self.ir_len) ** 2) for w in self.band_w])

    # -- 기하 ---------------------------------------------------------------
    def to_listener(self, p):
        """방 좌표 → 청취자 기준 (방위, 고각, 거리). 무대(-x 방향)가 정면."""
        d = np.asarray(p, float) - self.listener
        fx, fy, fz = -d[..., 0], -d[..., 1], d[..., 2]
        az = np.arctan2(fy, fx)
        el = np.arctan2(fz, np.hypot(fx, fy))
        return az, el, np.linalg.norm(d, axis=-1)

    def image_sources(self, src, max_order):
        """슈박스 이미지 소스 위치와 각 반사 횟수."""
        Lx, Ly, Lz = self.dim
        pos, refl = [], []
        rng_n = range(-max_order, max_order + 1)
        for nx in rng_n:
            for px in (0, 1):
                kx = abs(nx - px) + abs(nx)
                if kx > max_order:
                    continue
                x = (1 - 2 * px) * src[0] + 2 * nx * Lx
                for ny in rng_n:
                    for py in (0, 1):
                        ky = abs(ny - py) + abs(ny)
                        if kx + ky > max_order:
                            continue
                        y = (1 - 2 * py) * src[1] + 2 * ny * Ly
                        for nz in rng_n:
                            for pz in (0, 1):
                                kz = abs(nz - pz) + abs(nz)
                                if kx + ky + kz > max_order:
                                    continue
                                z = (1 - 2 * pz) * src[2] + 2 * nz * Lz
                                pos.append((x, y, z))
                                refl.append(kx + ky + kz)
        return np.array(pos), np.array(refl)

    # -- IR 합성 -------------------------------------------------------------
    def diffuse_tail(self, start, rt, rng, n_dirs=64):
        """64방향 독립 잡음 × 지수 감쇠 → 앰비소닉 확산 잔향 (C, ir_len). 레벨 미정규화."""
        T = self.ir_len
        az, el = fib_sphere(n_dirs)
        Y = sh(self.order, az, el)                       # (K, C)
        n = max(T - start, 1)
        t = np.arange(n) / FS
        env = np.exp(-6.91 * t / rt) * (1 - np.exp(-t / 0.06))
        noise = rng.standard_normal((n_dirs, n)).astype(np.float32) * env[None, :].astype(np.float32)
        out = np.zeros((Y.shape[1], T))
        out[:, start:] = Y.T @ noise
        return out

    def source_ir(self, src, q, rng, er_order=3, wet=1.0):
        """음원 1개 → 청취자 위치 앰비소닉 IR (C, ir_len). 직접음 온축 진폭 = 1/r.

        wet: 반사음·잔향 레벨 배율 (1 = 이론값). 명료도(C80) 조절용.
        """
        C, T = n_channels(self.order), self.ir_len
        q = np.asarray(q, float)
        pos, k = self.image_sources(np.asarray(src, float), er_order)
        az, el, dist = self.to_listener(pos)
        Y = sh(self.order, az, el)
        delay = np.round(dist / C_SOUND * FS).astype(int)
        keep = delay < T
        spec = np.zeros((C, T // 2 + 1), complex)
        t0 = int(np.min(dist) / C_SOUND * FS)
        for b in range(len(BANDS)):
            # 직접음: 온축 이득 1. 반사음: 지향성 평균(1/sqrt(Q)) × 반사 계수^k × wet
            amp = (self.beta[b] ** k) / dist * undb(-self.air[b] * dist)
            amp = np.where(k == 0, amp, amp / np.sqrt(q[b]) * wet)
            arr = np.zeros((C, T))
            for c in range(C):
                np.add.at(arr[c], delay[keep], amp[keep] * Y[keep, c])
            er_energy = np.sum(amp[(k > 0) & keep] ** 2)
            # 통계적 확산음 총 에너지 (직접음 1/r² 기준): 16π / (Q·A)
            e_total = 16 * np.pi / (q[b] * self.A[b]) * wet ** 2
            e_late = max(e_total - er_energy, 0.25 * e_total)
            spec += np.fft.rfft(arr, axis=-1) * self.band_w[b][None, :]
            tail = self.diffuse_tail(t0 + int(0.025 * FS), self.rt[b], rng)
            ts = np.fft.rfft(tail, axis=-1) * self.band_w[b][None, :]
            e_now = np.sum(np.abs(ts[0]) ** 2) * 2 / T      # Parseval 근사 (W 채널)
            spec += ts * np.sqrt(e_late * self.band_e[b] / max(e_now, 1e-20))
        return np.fft.irfft(spec, T, axis=-1)

    def pa_irs(self, rng, wet=1.0):
        """PA 좌/우 → 중앙 좌석 IR 두 개와 각 직접음 도달 지연(샘플)."""
        irs, delays = [], []
        for key in ("pa_left", "pa_right"):
            src = self.cfg[key]
            irs.append(self.source_ir(src, self.cfg["pa_q"], rng, wet=wet))
            delays.append(int(self.to_listener(np.array(src))[2] / C_SOUND * FS))
        return irs, delays
