"""B안 3단계: 방향성 레이트레이싱과 후기 잔향 합성.

음원에서 광선을 고르게 쏘고, 면에 닿을 때마다 산란 계수만큼의 확률로 난반사(램버트),
아니면 정반사시킨다. 청취 위치 둘레 반경 r 수신 구를 지나는 광선의 도착 시간·방향·대역 에너지를 모은다.

이미지 소스(ism.py)와 겹치지 않도록 정반사만 2번 이하 거친 경로(직접음 포함)는 기록하지 않는다.
그 에너지는 ism.py가 (1 - α)(1 - 산란)으로 이미 계산한다.

광선 경로(기하)는 흡음률과 무관하게 정해지므로, 검출마다 "지붕에 닿은 횟수"와
"지붕 외 흡음 곱"을 따로 저장한다. 그래서 지붕 라이너 비율을 바꿔 가며 RT60을 다시 계산하는 데
광선을 다시 쏠 필요가 없다 (calibrate).

에너지 단위: 직접음이 거리 d에서 1/d²가 되도록 맞춘다 (IR 진폭 제곱의 합과 같은 단위).
한 광선의 초기 에너지 4π/N, 검출 에너지 = 광선 에너지 × 수신 구 안 통과 길이 / 수신 구 부피.

사용:
    python -m arena360.raytrace --rays 100000
"""
import argparse
import json

import numpy as np
from numba import njit, prange

from . import geometry as geo
from .ambisonics import ORDER, fib_sphere, n_channels, sh
from .dsp import C_SOUND, FS

N_DIRS = 64          # 잔향 방향 칸 수 (venue.py 확산 잔향과 같은 피보나치 격자)


# -- numba 커널 -----------------------------------------------------------------
@njit(cache=True)
def _rand(state):
    """splitmix64 → [0, 1) 균등 난수. state는 길이 1 uint64 배열 (광선마다 따로)."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _nearest_hit(o, d, v0, e1, e2):
    best = 1e30
    bf = -1
    for f in range(v0.shape[0]):
        px = d[1] * e2[f, 2] - d[2] * e2[f, 1]
        py = d[2] * e2[f, 0] - d[0] * e2[f, 2]
        pz = d[0] * e2[f, 1] - d[1] * e2[f, 0]
        det = e1[f, 0] * px + e1[f, 1] * py + e1[f, 2] * pz
        if abs(det) < 1e-12:
            continue
        inv = 1.0 / det
        tx = o[0] - v0[f, 0]
        ty = o[1] - v0[f, 1]
        tz = o[2] - v0[f, 2]
        u = (tx * px + ty * py + tz * pz) * inv
        if u < 0.0 or u > 1.0:
            continue
        qx = ty * e1[f, 2] - tz * e1[f, 1]
        qy = tz * e1[f, 0] - tx * e1[f, 2]
        qz = tx * e1[f, 1] - ty * e1[f, 0]
        v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv
        if v < 0.0 or u + v > 1.0:
            continue
        t = (e2[f, 0] * qx + e2[f, 1] * qy + e2[f, 2] * qz) * inv
        if t > 1e-7 and t < best:
            best = t
            bf = f
    return best, bf


@njit(parallel=True, cache=True)
def _trace(src, lis, r_rec, v0, e1, e2, nrm, scat, keep, is_roof, n_rays, tmax_m, seed,
           skip_order, max_det, n_chunks, dt_m, max_roof, dgrid):
    """광선 추적 본체.

    dgrid (대역, 방위 칸, 고각 칸): 음원 지향 세기 격자 (pa_array 격자 규칙). (대역, 1, 1)이면 무지향.

    반환: 검출 버퍼 (거리, 방향, 지붕 횟수, 지붕 외 흡음 곱 × 통과 길이), 넘침 수,
    전역 감쇠 G[덩어리, 지붕 횟수, 대역, 시간 칸] = 모든 광선 에너지(지붕 외 흡음 곱)의 칸 평균 합.
    """
    nb = keep.shape[1]
    dist = np.full((n_rays, max_det), -1.0)
    dirs = np.zeros((n_rays, max_det, 3))
    roof = np.zeros((n_rays, max_det), np.int32)
    gain = np.zeros((n_rays, max_det, nb), np.float32)
    overflow = np.zeros(n_rays, np.int32)
    nbin = int(np.ceil(tmax_m / dt_m))
    G = np.zeros((n_chunks, max_roof + 1, nb, nbin))
    r2 = r_rec * r_rec
    per = (n_rays + n_chunks - 1) // n_chunks
    naz = dgrid.shape[1]
    nel = dgrid.shape[2]
    for c in prange(n_chunks):
        for i in range(c * per, min(n_rays, (c + 1) * per)):
            st = np.zeros(1, np.uint64)
            st[0] = np.uint64(seed) * np.uint64(0x2545F4914F6CDD1D) + np.uint64(i) * np.uint64(0x9E3779B97F4A7C15)
            # 균일한 구면 방향 (층화 없이 무작위)
            zc = 2.0 * _rand(st) - 1.0
            ph = 2.0 * np.pi * _rand(st)
            sr = np.sqrt(max(0.0, 1.0 - zc * zc))
            d = np.array([sr * np.cos(ph), sr * np.sin(ph), zc])
            o = src.copy()
            g = np.ones(nb)
            ia = int(np.round((np.arctan2(d[1], d[0]) + np.pi) / (2.0 * np.pi / naz))) % naz
            ie = 0
            if nel > 1:
                ie = int(np.round((np.arcsin(min(1.0, max(-1.0, zc))) + 0.5 * np.pi) / (np.pi / (nel - 1))))
                ie = min(max(ie, 0), nel - 1)
            for b in range(nb):
                g[b] = dgrid[b, ia, ie]
            nroof = 0
            order = 0
            spec_only = True
            path = 0.0
            ndet = 0
            while path < tmax_m:
                t, f = _nearest_hit(o, d, v0, e1, e2)
                if f < 0:
                    break                                    # 메시 틈으로 샜다 (닫힌 메시면 거의 없음)
                # 수신 구 통과 검사
                wx = lis[0] - o[0]
                wy = lis[1] - o[1]
                wz = lis[2] - o[2]
                tc = wx * d[0] + wy * d[1] + wz * d[2]
                if tc > 0.0 and tc < t:
                    d2 = wx * wx + wy * wy + wz * wz - tc * tc
                    if d2 < r2 and not (spec_only and order <= skip_order):
                        if ndet < max_det:
                            chord = 2.0 * np.sqrt(r2 - d2)
                            dist[i, ndet] = path + tc
                            dirs[i, ndet, 0] = -d[0]
                            dirs[i, ndet, 1] = -d[1]
                            dirs[i, ndet, 2] = -d[2]
                            roof[i, ndet] = nroof
                            for b in range(nb):
                                gain[i, ndet, b] = g[b] * chord
                            ndet += 1
                        else:
                            overflow[i] += 1
                # 전역 감쇠: 이 구간(path ~ path+t) 동안 광선 에너지는 일정 → 겹치는 칸에 나눠 더한다
                kr = min(nroof, max_roof)
                p0 = path
                p1 = min(path + t, tmax_m)
                while p0 < p1:
                    k = int(p0 / dt_m)
                    if (k + 1) * dt_m <= p0:                 # 부동소수 경계에서 멈추지 않도록
                        k += 1
                    if k >= nbin:
                        break
                    edge = min((k + 1) * dt_m, p1)
                    w = (edge - p0) / dt_m
                    for b in range(nb):
                        G[c, kr, b, k] += g[b] * w
                    p0 = edge
                path += t
                o = o + t * d
                n = nrm[f]
                if d[0] * n[0] + d[1] * n[1] + d[2] * n[2] > 0.0:
                    # 면 뒤쪽(공기가 아닌 쪽)에서 닿았다 = 수치 오차로 장애물 속이나 메시 밖으로 샌 광선.
                    # 흡음 없이 갇혀 잔향 꼬리를 늘이므로 버린다
                    overflow[i] -= 1000000
                    break
                if is_roof[f]:
                    nroof += 1
                else:
                    for b in range(nb):
                        g[b] *= keep[f, b]
                if _rand(st) < scat[f]:
                    # 램버트 난반사: 법선 둘레 cos 가중 방향
                    spec_only = False
                    u1 = _rand(st)
                    u2 = _rand(st)
                    rr = np.sqrt(u1)
                    th = 2.0 * np.pi * u2
                    # 법선에 수직인 두 축
                    if abs(n[0]) < 0.9:
                        ax = np.array([1.0, 0.0, 0.0])
                    else:
                        ax = np.array([0.0, 1.0, 0.0])
                    tx = np.cross(n, ax)
                    tx = tx / np.sqrt(tx[0] ** 2 + tx[1] ** 2 + tx[2] ** 2)
                    ty = np.cross(n, tx)
                    d = rr * np.cos(th) * tx + rr * np.sin(th) * ty + np.sqrt(max(0.0, 1.0 - u1)) * n
                else:
                    d = d - 2.0 * (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]) * n
                o = o + 1e-6 * n
                order += 1
    return dist, dirs, roof, gain, overflow, G


# -- 파이썬 쪽 ------------------------------------------------------------------
class Detections:
    """수신 구 검출 기록과, 지붕 라이너 비율에 따른 에너지·히스토그램·RT60 계산."""

    def __init__(self, dist, dirs, roof, gain, n_rays, r_rec, materials, air_db_per_m, overflow,
                 G=None, dt=0.01):
        self.dist = dist
        self.dirs = dirs
        self.roof = roof
        self.gain = gain.astype(float)
        self.n_rays = n_rays
        self.r_rec = r_rec
        self.materials = materials
        self.air = np.asarray(air_db_per_m, float) / (10 * np.log10(np.e))   # 1/m (에너지)
        self.overflow = int(overflow)
        self.time = dist / C_SOUND
        self.G = G                     # (지붕 횟수, 대역, 칸) 전역 감쇠
        self.dt = dt

    def _keep_roof(self, liner):
        if "roof_membrane" in self.materials:
            return 1.0 - geo.band_alpha("roof", liner, self.materials)
        return np.ones(self.gain.shape[1])                     # 지붕이 없는 메시 (테스트용 상자 등)

    def global_decay(self, liner):
        """모든 광선 에너지 합의 시간 변화 (대역, 칸). 공간 평균 에너지 감쇠에 해당한다.

        수신 구 검출보다 표본이 훨씬 많아 RT60 추정이 안정적이다 (검출은 방향·초기 세기에 쓴다).
        """
        kr = self._keep_roof(liner)
        k = np.arange(self.G.shape[0])
        D = np.einsum("kbt,kb->bt", self.G, kr[None, :] ** k[:, None])
        t = (np.arange(D.shape[1]) + 0.5) * self.dt
        return D * np.exp(-self.air[:, None] * C_SOUND * t[None, :])

    def energy(self, liner):
        """검출별 대역 에너지 (n, 대역) [직접음 = 1/d² 단위]."""
        keep_roof = self._keep_roof(liner)
        e0 = 4 * np.pi / self.n_rays / (4.0 / 3.0 * np.pi * self.r_rec ** 3)
        return (e0 * self.gain * keep_roof[None, :] ** self.roof[:, None]
                * np.exp(-self.air[None, :] * self.dist[:, None]))

    def histogram(self, liner, dt=0.01, tmax=None):
        """시간 칸별 대역 에너지 (대역, 칸)과 칸 시작 시각."""
        tmax = tmax or float(self.time.max()) + dt
        nbin = int(np.ceil(tmax / dt))
        idx = np.minimum((self.time / dt).astype(int), nbin - 1)
        E = self.energy(liner)
        H = np.zeros((E.shape[1], nbin))
        for b in range(E.shape[1]):
            H[b] = np.bincount(idx, weights=E[:, b], minlength=nbin)
        return H, np.arange(nbin) * dt

    def rt60(self, liner, lo=-5.0, hi=-35.0, source="global"):
        """대역별 T30 (s): 감쇠 곡선 Schroeder 적분의 lo~hi dB 기울기.

        source="global"이면 전역 감쇠(기본, 안정적), "receiver"면 수신 구 검출 히스토그램.
        """
        if source == "global":
            H = self.global_decay(liner)
            t = np.arange(H.shape[1]) * self.dt
        else:
            H, t = self.histogram(liner, self.dt)
        out = np.zeros(H.shape[0])
        for b in range(H.shape[0]):
            sch = np.cumsum(H[b][::-1])[::-1]
            if sch[0] <= 0:
                out[b] = np.nan
                continue
            sch_db = 10 * np.log10(np.maximum(sch / sch[0], 1e-30))
            m = (sch_db <= lo) & (sch_db >= hi)
            if m.sum() < 3:
                out[b] = np.nan
                continue
            k = np.polyfit(t[m], sch_db[m], 1)[0]
            out[b] = -60.0 / k if k < 0 else np.nan
        return out

    def calibrate(self, rt60_500, lo=0.0, hi=1.0):
        """레이트레이싱 500 Hz T30이 목표가 되는 지붕 라이너 비율. 반환 (비율, 대역 T30, 도달 여부)."""
        f = lambda s: self.rt60(s)[geo.I500]
        if f(lo) < rt60_500:
            return lo, self.rt60(lo), False
        if f(hi) > rt60_500:
            return hi, self.rt60(hi), False
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if f(mid) > rt60_500:
                lo = mid
            else:
                hi = mid
        s = 0.5 * (lo + hi)
        return s, self.rt60(s), True

    def tail_ir(self, liner, rng, T, q=None, order=ORDER, t_x=0.15, dt_dir=0.05, wet=1.0):
        """후기·산란 성분 앰비소닉 IR (C, T): 방향별로 성형한 잡음.

        세기: t_x까지는 수신 구 검출 히스토그램, 그 뒤는 전역 감쇠 곡선을 검출 세기에 맞춰 늘인 것
        (늦은 시간 검출은 표본이 적어 들쭉날쭉하므로). 방향: t_x까지는 dt_dir 칸별 64방향 비율,
        그 뒤는 t_x 이후 검출 전체의 평균 비율.
        q를 주면 대역 에너지를 1/Q로 줄인다 (PA 지향성 평균, venue.py와 같은 근사). 광선을 지향 격자로
        쏘았다면 q는 주지 않는다. wet: 진폭 배율.
        """
        from .venue import band_weights
        dt = self.dt
        E = self.energy(liner)
        Gd = self.global_decay(liner)
        if q is not None:
            qq = np.asarray(q, float)
            E = E / qq[None, :]
            Gd = Gd / qq[:, None]
        nb = E.shape[1]
        az, el = fib_sphere(N_DIRS)
        dv = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        # 검출 방향(방 좌표) → 청취자 기준 가장 가까운 방향 칸. 정면 = -x, 왼쪽 = -y
        lv = np.c_[-self.dirs[:, 0], -self.dirs[:, 1], self.dirs[:, 2]]
        kdir = np.argmax(lv @ dv.T, axis=1)
        nbin = int(np.ceil(T / FS / dt))
        tb = np.minimum((self.time / dt).astype(int), nbin - 1)
        nx = int(round(t_x / dt))
        ncb = int(np.ceil(t_x / dt_dir)) + 1                    # 마지막 칸 = t_x 이후 평균
        cb = np.minimum((self.time / dt_dir).astype(int), ncb - 1)
        Y = sh(order, az, el)                                   # (방향, C)
        W = band_weights(np.fft.rfftfreq(T, 1 / FS))
        noise = rng.standard_normal((N_DIRS, T))
        spb = dt * FS
        t_s = np.arange(T) / FS
        centers = (np.arange(nbin) + 0.5) * dt
        C = n_channels(order)
        spec = np.zeros((C, T // 2 + 1), complex)
        for b in range(nb):
            H = np.bincount(tb, weights=E[:, b], minlength=nbin)[:nbin]
            g = np.zeros(nbin)
            m = min(nbin, Gd.shape[1])
            g[:m] = Gd[b, :m]
            # 검출과 전역 감쇠의 비율을 t_x 뒤 0.3 s 구간에서 맞춘다
            win = slice(nx, min(nbin, nx + int(round(0.3 / dt))))
            A = H[win].sum() / max(g[win].sum(), 1e-30)
            Hs = np.where(np.arange(nbin) < nx, H, A * g)
            D = np.zeros((ncb, N_DIRS))
            np.add.at(D, (cb, kdir), E[:, b])
            D = D + 1e-3 * D.sum(axis=1, keepdims=True) / N_DIRS + 1e-30
            frac = D / D.sum(axis=1, keepdims=True)
            env = np.interp(t_s, centers, Hs / spb, left=0.0)
            if len(self.time):
                env[t_s < self.time.min()] = 0.0
            fr = frac[np.minimum((t_s / dt_dir).astype(int), ncb - 1)]   # (T, 방향)
            sig = (np.sqrt(env)[None, :] * np.sqrt(fr.T)) * noise          # (방향, T)
            x = Y.T @ sig                                                  # (C, T)
            # 대역 값은 "그 대역에서의 광대역 세기"이므로 대역 필터만 곱한다 (모든 대역 합 = 1)
            spec += np.fft.rfft(x, axis=-1) * W[b][None, :]
        return wet * np.fft.irfft(spec, T, axis=-1)


class RayTracer:
    def __init__(self, mesh, materials=geo.MATERIALS, n_rays=100_000, r_rec=3.0, tmax=4.0,
                 air_db_per_m=geo.AIR_DB_PER_M, scatter_band=4, skip_order=2, max_det=32,
                 dt=0.01, max_roof=63, n_chunks=64):
        self.mesh = mesh
        self.materials = materials
        self.n_rays = int(n_rays)
        self.r_rec = float(r_rec)
        self.tmax = float(tmax)
        self.air = air_db_per_m
        self.skip_order = skip_order
        self.max_det = max_det
        self.dt = dt
        self.max_roof = max_roof
        self.n_chunks = n_chunks
        t = mesh.tri
        self.v0 = np.ascontiguousarray(t[:, 0])
        self.e1 = np.ascontiguousarray(t[:, 1] - t[:, 0])
        self.e2 = np.ascontiguousarray(t[:, 2] - t[:, 0])
        self.nrm = np.ascontiguousarray(mesh.normals)
        names = mesh.material
        self.is_roof = np.array([m == "roof" for m in names])
        nb = len(geo.BANDS)
        self.keep = np.ones((len(names), nb))
        self.scat = np.zeros(len(names))
        for i, m in enumerate(names):
            if m == "roof":
                s = materials["roof_liner"]["scatter"]
            else:
                self.keep[i] = 1.0 - geo.band_alpha(m, 0.0, materials)
                s = materials[m]["scatter"]
            # 광선 경로는 대역과 무관해야 하므로 산란 확률은 한 대역(기본 1 kHz) 값을 쓴다
            self.scat[i] = s[scatter_band]

    def run(self, src, listener, seed=0, dgrid=None):
        """광선 추적. dgrid: 음원 지향 세기 격자 (대역, 방위, 고각), 없으면 무지향."""
        if dgrid is None:
            dgrid = np.ones((len(geo.BANDS), 1, 1))
        dist, dirs, roof, gain, ovf, G = _trace(
            np.asarray(src, float), np.asarray(listener, float), self.r_rec,
            self.v0, self.e1, self.e2, self.nrm, self.scat, self.keep, self.is_roof,
            self.n_rays, self.tmax * C_SOUND, int(seed), int(self.skip_order), int(self.max_det),
            int(self.n_chunks), self.dt * C_SOUND, int(self.max_roof),
            np.ascontiguousarray(dgrid, dtype=np.float64))
        m = dist >= 0
        return Detections(dist[m], dirs[m], roof[m], gain[m], self.n_rays, self.r_rec,
                          self.materials, self.air, ovf.sum(), G.sum(axis=0), self.dt)


def measure_source(cfg):
    """잔향 시간 보정용 무지향 음원 위치: 무대 앞선에서 3 m 안쪽, 무대 바닥 위 1.5 m, 가운데."""
    st = cfg["stage"]
    return np.array([st["front_x"] - 3.0, 0.0, st["height"] + 1.5])


def calibration_trace(tracer, cfg, seat, seed, n_seeds=3):
    """무지향 측정 음원 추적을 시드 n_seeds개로 돌려 전역 감쇠를 평균한 Detections (보정 전용).

    광선 수가 n_seeds배가 된 한 번의 추적과 같다. 검출 목록은 첫 시드 것만 남긴다 (보정에는 G만 쓴다).
    """
    src = measure_source(cfg)
    runs = [tracer.run(src, seat, seed + 1000 * k) for k in range(max(1, int(n_seeds)))]
    det = runs[0]
    det.G = sum(r.G for r in runs) / len(runs)
    return det


def arena_irs(cfg=None, rt60_500=2.0, rng=None, q=None, n_rays=100_000, seed=None, ir_seconds=None,
              log=None, pa_model="array", wet=1.0, calib_seeds=3, seat_eq=True, direct_hrtf=True):
    """PA → 청취 위치 3차 앰비소닉 IR 두 개(왼쪽·오른쪽 채널 입력용) = 이미지 소스 + 레이트레이싱.

    pa_model:
      "array" (기본) — pa_array.py의 흔한 아레나 배치. 메인 라인어레이 L/R + 서브(매단 L/R, 바닥).
          채널 IR = 메인(80 Hz 고역) + 0.5 × 서브 합(저역, 모노 (L+R)/2 급전). 각 묶음은 자기 지향
          패턴으로 광선을 쏘고 반사음을 줄이며, 서브는 좌석에서 메인 직접음 시각에 맞춰 지연 정렬한다.
      "point" — 좌우 점음원 하나씩, 반사·잔향을 평균 지향 계수 1/Q로 줄이는 이전 근사.
    지붕 라이너 비율은 잔향 시간 측정 관례(ISO 3382)처럼 무대 위 무지향 음원(measure_source)으로 쏜
    레이트레이싱 500 Hz T30이 rt60_500이 되도록 정한다. 방의 성질이라 PA 지향과 무관하다. 닿지 못하면
    가장 가까운 끝값을 쓰고 report["reached"] = False로 알린다. 난수는 rng 하나에서만 뽑는다.
    wet: 반사·잔향 진폭 배율 (직접음은 그대로).
    seat_eq: "array"일 때 시스템 튜닝 가정을 더한다 (2026-12-16, 보컬이 먹먹하다는 피드백):
        (1) 묶음별로 좌석까지의 공기 흡수를 되돌리는 EQ, (2) 좌석 무지향(W) 응답 0~50 ms를 1/3옥타브로 재서
        평탄하게 맞추는 EQ (감쇠 최대 6 dB, 부스트 최대 3 dB). 실제 시스템 엔지니어가 FOH에서 측정 마이크로 하는 튜닝에 해당한다.
    direct_hrtf: "array"일 때 메인 직접음을 앰비소닉에서 빼서 report["direct"]로 돌려준다
        ([채널별 (압력 IR (T,), 방위, 고각 라디안)]). 파이프라인이 원래 HRTF로 바로 렌더링한다.
        3차 앰비소닉으로는 좌우 PA 두 직접음의 귀 간섭(가운데 상의 콤 필터)이 2 kHz 위에서 틀어져
        1~3 kHz가 꺼지기 때문이다 (2026-12-16 보컬 먹먹함 분석).
    calib_seeds: 보정용 무지향 추적을 다른 시드로 몇 번 돌려 전역 감쇠를 평균할지 (2026-12-15 사용자 결정 3).
        드물게 오래 사는 광선 때문에 한 번만 돌리면 500 Hz T30이 ±5% 흔들린다.
    반환 (irs, delays[샘플], report).
    """
    from .ism import ImageSourceModel
    from .venue import DEFAULT_VENUE
    cfg = cfg or geo.load_arena()
    rng = rng if rng is not None else np.random.default_rng(0)
    seed = int(rng.integers(2 ** 31)) if seed is None else seed
    seat = np.asarray(cfg["seat"], float)
    mesh = geo.build_mesh(cfg)
    tracer = RayTracer(mesh, n_rays=n_rays)
    T = int((ir_seconds or tracer.tmax) * FS)

    if pa_model == "point":
        q = DEFAULT_VENUE["pa_q"] if q is None else q
        srcs = [(k, np.asarray(cfg[k], float), None, None) for k in ("pa_left", "pa_right")]
    elif pa_model == "array":
        from . import pa_array
        q = None
        srcs = [(g.name, g.center, g, g.gain ** 2) for g in pa_array.build_system(cfg)]
    else:
        raise ValueError(f"알 수 없는 pa_model: {pa_model}")

    dets = []
    for i, (name, c, grp, dg) in enumerate(srcs):
        tr = tracer
        if grp is not None and grp.kind == "sub":
            tr = RayTracer(mesh, n_rays=max(5_000, n_rays // 4))   # 서브는 저역만 → 광선 적게
        dets.append(tr.run(c, seat, seed + i, dgrid=dg))
    omni = calibration_trace(tracer, cfg, seat, seed + len(srcs), calib_seeds)
    liner, rt, ok = omni.calibrate(rt60_500)
    ism = ImageSourceModel(mesh, liner=liner)

    parts = []
    directs = {}
    for (name, c, grp, dg), det in zip(srcs, dets):
        split = grp is not None and grp.kind == "main" and direct_hrtf
        res = ism.early_ir(c, seat, T, q=q, amp=None if grp is None else grp.amp, wet=wet, split_direct=split)
        early, arr = res[0], res[1]
        tail = det.tail_ir(liner, rng, T, q=q, wet=wet)
        d0 = int(np.linalg.norm(c - seat) / C_SOUND * FS)
        ir = early + tail
        p_dir = res[2] if split else None
        if grp is not None and seat_eq:
            from . import pa_array
            ir = pa_array.air_compensate(ir, np.linalg.norm(c - seat), T)
            if p_dir is not None:
                p_dir = pa_array.air_compensate(p_dir[None, :], np.linalg.norm(c - seat), T)[0]
        if p_dir is not None:
            from .ism import to_listener_angles
            az, el = to_listener_angles(np.asarray(c, float) - seat)
            directs[grp.name] = [p_dir, float(np.deg2rad(az)), float(np.deg2rad(el))]
        parts.append((grp, ir, d0))

    if pa_model == "point":
        irs = [p[1] for p in parts]
        delays = [p[2] for p in parts]
        groups = {}
    else:
        from . import pa_array
        f = np.fft.rfftfreq(T, 1 / FS)
        mains = [p for p in parts if p[0].kind == "main"]
        subs = [p for p in parts if p[0].kind == "sub"]
        d_main = mains[0][2]
        hp = pa_array.crossover(f, "main")
        lp = pa_array.crossover(f, "sub")
        sub = np.zeros_like(mains[0][1])
        for grp, ir, d0 in subs:
            sh_ = d_main - d0                       # 좌석에서 메인 직접음 시각에 맞춘다
            x = np.zeros_like(ir)
            if sh_ >= 0:
                x[:, sh_:] = ir[:, :T - sh_]
            else:
                x[:, :T + sh_] = ir[:, -sh_:]
            sub += x / len(subs)
        sub = np.fft.irfft(np.fft.rfft(sub, axis=-1) * lp[None, :], T, axis=-1)
        irs = []
        direct_list = []
        for grp, ir, d0 in mains:                   # 순서: main_L, main_R
            m = np.fft.irfft(np.fft.rfft(ir, axis=-1) * hp[None, :], T, axis=-1)
            irs.append(m + 0.5 * sub)
            if grp.name in directs:
                p, az, el = directs[grp.name]
                direct_list.append([np.fft.irfft(np.fft.rfft(p) * hp, T), az, el])
        delays = [p[2] for p in mains]
        groups = {p[0].name: {"center": [round(float(x), 2) for x in p[0].center],
                              "seat_delay_ms": round(p[2] / FS * 1000, 1)} for p in parts}
        if seat_eq:
            irs, eq_db, direct_list = pa_array.seat_tuning(irs, delays[0], T, direct_list)
            groups["seat_eq_db"] = {f"{c:.0f}": round(float(v), 1) for c, v in eq_db.items()}
    report = {"roof_liner_fraction": float(liner), "reached": bool(ok), "pa_model": pa_model,
              "calib_seeds": int(calib_seeds),
              "rt60_raytrace": [float(x) for x in rt], "groups": groups}
    if pa_model == "array" and direct_hrtf:
        report["direct"] = direct_list
    if log:
        log(f"[공연장] 3D 아레나 ({'라인어레이+서브' if pa_model == 'array' else '점음원'} PA) | "
            f"지붕 라이너 {liner:.2f} | 레이트레이싱 RT60 500Hz {rt[geo.I500]:.2f}s"
            + ("" if ok else f" (목표 {rt60_500:.2f}s에 못 닿음)"))
    return irs, delays, report


def summary(cfg=None, rt60_500=2.0, n_rays=100_000, seed=0):
    """무대 위 무지향 측정 음원 → 중앙 좌석 레이트레이싱 RT60과 Eyring 비교, 라이너 비율 재보정."""
    cfg = cfg or geo.load_arena()
    mesh = geo.build_mesh(cfg)
    det = RayTracer(mesh, n_rays=n_rays).run(measure_source(cfg), cfg["seat"], seed)
    liner_e, rt_e, ok_e = geo.calibrate_roof(mesh, rt60_500)
    liner_r, rt_r, ok_r = det.calibrate(rt60_500)
    r = lambda a: [round(float(x), 2) for x in a]
    return {
        "rays": n_rays, "detections": int(len(det.dist)), "overflow": det.overflow,
        "target_rt60_500": rt60_500,
        "eyring": {"liner": round(float(liner_e), 3), "reached": bool(ok_e), "rt60": r(rt_e)},
        "raytrace_at_eyring_liner": r(det.rt60(liner_e)),
        "raytrace_bare_membrane": r(det.rt60(0.0)),
        "raytrace_full_liner": r(det.rt60(1.0)),
        "raytrace_calibrated": {"liner": round(float(liner_r), 3), "reached": bool(ok_r),
                                "rt60": r(rt_r)},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="arena360.raytrace",
                                 description="중앙 좌석 레이트레이싱 RT60, Eyring 비교와 지붕 보정")
    ap.add_argument("--arena", help="형상 설정 JSON (geometry.DEFAULT_ARENA 키 덮어쓰기)")
    ap.add_argument("--rt60", type=float, default=2.0, help="500 Hz 만석 RT60 목표 (s, 기본 2.0)")
    ap.add_argument("--rays", type=int, default=100_000, help="광선 수 (기본 100,000)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = geo.load_arena(json.load(open(a.arena, encoding="utf-8")) if a.arena else None)
    print(json.dumps(summary(cfg, a.rt60, a.rays, a.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
