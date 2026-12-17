"""2단계 공연장 음향 (초기 반사): 다면체 메시의 이미지 소스법(초기 반사)과 3차 앰비소닉 인코딩.

`geometry.Mesh`의 같은 평면 삼각형을 한 반사면으로 묶고, 2차 반사까지 이미지 소스를 만든다.
각 경로는 (1) 반사점이 실제 면 안에 있는지, (2) 경로 중간에 가리는 면이 없는지 확인한다.
반사마다 정반사 에너지 비율 (1 - 흡음률)(1 - 산란 계수)를 곱한다. 산란된 에너지는
레이트레이싱(raytrace.py)이 맡는다.

좌표 관례는 venue.py와 같다: 무대(-x 쪽)를 보는 방향이 정면, 왼쪽(+y)이 방위 +.

사용:
    python -m arena360.ism            # 기본 아레나, PA → 중앙 좌석 초기 반사 요약
"""
import argparse
import json

import numpy as np

from .ambisonics import ORDER, n_channels, sh
from .dsp import C_SOUND, FS, undb
from . import geometry as geo


def _plane_groups(mesh, tol_n=1e-6, tol_d=1e-4):
    """같은 평면(법선·거리 같음, 법선 방향도 같음)의 삼각형 묶음.

    반환: normals (P, 3), offsets (P,) [n·x = d], tri_group (F,) 각 삼각형의 묶음 번호.
    """
    n = mesh.normals
    d = np.einsum("ij,ij->i", n, mesh.tri[:, 0])
    key = np.c_[np.round(n / tol_n) * tol_n, np.round(d / tol_d) * tol_d]
    # 반올림 경계 문제를 줄이려고 정렬 후 인접 비교로 묶는다
    order = np.lexsort(key.T[::-1])
    group = np.empty(len(n), int)
    g = -1
    prev = None
    for i in order:
        if prev is None or np.max(np.abs(n[i] - n[prev])) > 1e-5 or abs(d[i] - d[prev]) > 1e-3:
            g += 1
        group[i] = g
        prev = i
    P = g + 1
    normals = np.zeros((P, 3))
    offsets = np.zeros(P)
    for k in range(P):
        m = group == k
        normals[k] = n[m][0]
        offsets[k] = d[m][0]
    return normals, offsets, group


class ImageSourceModel:
    """메시 하나에 대한 이미지 소스 계산기.

    materials, liner는 geometry.band_alpha와 같은 뜻. scatter=False면 산란 계수를 무시한다
    (슈박스 비교 테스트용).
    """

    def __init__(self, mesh, materials=geo.MATERIALS, liner=0.0, scatter=True,
                 air_db_per_m=geo.AIR_DB_PER_M):
        self.mesh = mesh
        self.normals, self.offsets, self.group = _plane_groups(mesh)
        self.tri = mesh.tri
        nb = len(geo.BANDS)
        # 묶음별 대역 반사 진폭 계수 sqrt((1-α)(1-s))
        self.refl = np.zeros((len(self.offsets), nb))
        for k in range(len(self.offsets)):
            name = mesh.material[np.where(self.group == k)[0][0]]
            a = geo.band_alpha(name, liner, materials)
            if name == "roof":
                s = np.array(materials["roof_liner"]["scatter"], float)
            else:
                s = np.array(materials[name]["scatter"], float)
            spec = (1 - a) * ((1 - s) if scatter else 1.0)
            self.refl[k] = np.sqrt(np.clip(spec, 0.0, 1.0))
        self.air = np.asarray(air_db_per_m, float)
        # 묶음별 삼각형 목록 (안쪽 판정용, CSR 형식)
        self.gorder = np.argsort(self.group, kind="stable")
        self.gcount = np.bincount(self.group, minlength=len(self.offsets))
        self.gstart = np.concatenate([[0], np.cumsum(self.gcount)[:-1]])

    # -- 기하 --------------------------------------------------------------------
    def _mirror(self, p, g):
        """점 p (..., 3)를 평면 g (...,)에 대해 대칭 이동."""
        n = self.normals[g]
        dist = np.einsum("...j,...j->...", p, n) - self.offsets[g]
        return p - 2 * dist[..., None] * n

    def _hit_plane(self, a, b, g):
        """선분 a→b가 평면 g와 만나는 점과 매개변수 t (평행이면 t = nan)."""
        n = self.normals[g]
        da = np.einsum("...j,...j->...", a, n) - self.offsets[g]
        db = np.einsum("...j,...j->...", b, n) - self.offsets[g]
        den = da - db
        t = np.where(np.abs(den) > 1e-12, da / np.where(np.abs(den) > 1e-12, den, 1.0), np.nan)
        return a + t[..., None] * (b - a), t

    def _inside_group(self, x, g, eps=1e-7):
        """점 x (M, 3)가 묶음 g (M,)의 삼각형 중 하나 안에 있는지."""
        M = len(g)
        if M == 0:
            return np.zeros(0, bool)
        cnt = self.gcount[g]
        cand = np.repeat(np.arange(M), cnt)                         # (점, 삼각형) 쌍
        offs = np.arange(cand.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        tid = self.gorder[self.gstart[g][cand] + offs]
        t = self.tri[tid]
        v0 = t[:, 1] - t[:, 0]
        v1 = t[:, 2] - t[:, 0]
        v2 = x[cand] - t[:, 0]
        d00 = np.einsum("kj,kj->k", v0, v0)
        d01 = np.einsum("kj,kj->k", v0, v1)
        d11 = np.einsum("kj,kj->k", v1, v1)
        d20 = np.einsum("kj,kj->k", v2, v0)
        d21 = np.einsum("kj,kj->k", v2, v1)
        den = d00 * d11 - d01 ** 2
        den = np.where(np.abs(den) > 1e-18, den, 1.0)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        inside = (v >= -eps) & (w >= -eps) & (v + w <= 1 + eps)
        return np.bincount(cand[inside], minlength=M) > 0

    def _occluded(self, a, b, skip=1e-4):
        """선분 a→b 사이(양 끝 skip m 제외)를 가리는 면이 있는지."""
        d = b - a
        L = np.linalg.norm(d)
        if L < 2 * skip:
            return False
        dist, _ = self.mesh.ray_hits(a, d / L)
        return bool(np.any((dist > skip) & (dist < L - skip)))

    # -- 경로 --------------------------------------------------------------------
    def arrivals(self, src, listener, max_order=2):
        """음원 → 청취자 경로 목록 (직접음 포함).

        반환 dict: dist (n,), order (n,), image (n, 3), first_dir (n, 3) 청취자에서 본 도착 방향 단위벡터,
        launch (n, 3) 음원에서 나가는 방향 단위벡터,
        refl (n, 대역) 반사 진폭 계수 곱, planes (n, max_order) 반사면 번호(-1 = 없음).
        """
        S = np.asarray(src, float)
        L = np.asarray(listener, float)
        P = len(self.offsets)
        out = {"dist": [], "order": [], "image": [], "refl": [], "planes": [], "launch": []}
        nb = self.refl.shape[1]

        def add(img, order, refl, planes, first_pt):
            out["launch"].append(first_pt - S)                # 음원에서 나가는 방향 (지향 패턴용)
            out["dist"].append(float(np.linalg.norm(img - L)))
            out["order"].append(order)
            out["image"].append(img)
            out["refl"].append(refl)
            out["planes"].append(list(planes) + [-1] * (max_order - len(planes)))

        if not self._occluded(S, L):
            add(S, 0, np.ones(nb), [], L)

        if max_order >= 1:
            gs = np.arange(P)
            front = np.einsum("ij,j->i", self.normals, S) - self.offsets > 1e-9
            I1 = self._mirror(np.broadcast_to(S, (P, 3)), gs)
            X, t = self._hit_plane(np.broadcast_to(L, (P, 3)), I1, gs)
            ok = front & (t > 0) & (t < 1)
            ok[ok] = self._inside_group(X[ok], gs[ok])
            for g in np.where(ok)[0]:
                if not self._occluded(S, X[g]) and not self._occluded(X[g], L):
                    add(I1[g], 1, self.refl[g], [g], X[g])

        if max_order >= 2:
            g1, g2 = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
            g1, g2 = g1.ravel(), g2.ravel()
            keep = g1 != g2
            g1, g2 = g1[keep], g2[keep]
            front1 = np.einsum("ij,j->i", self.normals, S) - self.offsets > 1e-9
            I1all = self._mirror(np.broadcast_to(S, (P, 3)), np.arange(P))
            keep = front1[g1]
            g1, g2 = g1[keep], g2[keep]
            I1 = I1all[g1]
            # 첫 이미지가 두 번째 면 앞쪽에 있어야 한다
            f2 = np.einsum("ij,ij->i", self.normals[g2], I1) - self.offsets[g2] > 1e-9
            g1, g2, I1 = g1[f2], g2[f2], I1[f2]
            I2 = self._mirror(I1, g2)
            X2, t2 = self._hit_plane(np.broadcast_to(L, I2.shape), I2, g2)
            ok = (t2 > 0) & (t2 < 1)
            g1, g2, I1, I2, X2 = g1[ok], g2[ok], I1[ok], I2[ok], X2[ok]
            ok = self._inside_group(X2, g2)
            g1, g2, I1, I2, X2 = g1[ok], g2[ok], I1[ok], I2[ok], X2[ok]
            X1, t1 = self._hit_plane(X2, I1, g1)
            ok = (t1 > 0) & (t1 < 1)
            g1, g2, I1, I2, X1, X2 = g1[ok], g2[ok], I1[ok], I2[ok], X1[ok], X2[ok]
            ok = self._inside_group(X1, g1)
            for k in np.where(ok)[0]:
                if (not self._occluded(S, X1[k]) and not self._occluded(X1[k], X2[k])
                        and not self._occluded(X2[k], L)):
                    add(I2[k], 2, self.refl[g1[k]] * self.refl[g2[k]], [g1[k], g2[k]], X1[k])

        res = {k: np.array(v) for k, v in out.items()}
        res["image"] = res["image"].reshape(-1, 3)
        res["launch"] = res["launch"].reshape(-1, 3)
        res["launch"] = res["launch"] / np.maximum(np.linalg.norm(res["launch"], axis=1, keepdims=True), 1e-12)
        res["refl"] = res["refl"].reshape(-1, nb)
        res["planes"] = res["planes"].reshape(len(res["dist"]), max_order).astype(int)
        d = res["image"] - L
        res["first_dir"] = d / np.linalg.norm(d, axis=1, keepdims=True)
        o = np.argsort(res["dist"], kind="stable")
        return {k: v[o] for k, v in res.items()}

    # -- IR ----------------------------------------------------------------------
    def band_gains(self, arr, q=None, amp=None):
        """경로별 대역 진폭 (n, 대역): 반사 계수 × 1/r × 공기 흡음 × 지향 이득.

        지향 이득: amp(나가는 방향 (n, 3)) → (n, 대역) 진폭 함수를 주면 그것(pa_array.Group.amp),
        아니면 q로 반사음만 1/sqrt(Q) (venue.py와 같은 평균 근사).
        """
        r = arr["dist"][:, None]
        g = arr["refl"] / r * undb(-self.air[None, :] * r)
        if amp is not None:
            g = g * amp(arr["launch"])
        elif q is not None:
            q = np.asarray(q, float)
            g = np.where(arr["order"][:, None] == 0, g, g / np.sqrt(q)[None, :])
        return g

    def early_ir(self, src, listener, T, q=None, max_order=2, order=ORDER, amp=None, wet=1.0,
                 split_direct=False):
        """초기 반사 앰비소닉 IR (C, T). venue.py와 같은 대역 분할로 대역별 진폭을 입힌다.

        wet: 반사음 진폭 배율 (직접음은 그대로).
        split_direct: True면 직접음을 앰비소닉에서 빼고 무지향 압력 IR (T,)로 따로 돌려준다
            → 반환 (ir, arr, p_direct). 직접음을 고해상도 HRTF로 바로 렌더링하려고 쓴다.
        """
        from .venue import band_weights
        arr = self.arrivals(src, listener, max_order)
        g = self.band_gains(arr, q, amp)
        g = np.where(arr["order"][:, None] == 0, g, g * wet)
        dvec = arr["first_dir"]
        az = np.arctan2(-dvec[:, 1], -dvec[:, 0])
        el = np.arctan2(dvec[:, 2], np.hypot(dvec[:, 0], dvec[:, 1]))
        Y = sh(order, az, el)                                 # (n, C)
        delay = np.round(arr["dist"] / C_SOUND * FS).astype(int)
        keep = delay < T
        W = band_weights(np.fft.rfftfreq(T, 1 / FS))
        C = n_channels(order)
        dmask = arr["order"] == 0
        amb = keep & ~dmask if split_direct else keep
        spec = np.zeros((C, T // 2 + 1), complex)
        pspec = np.zeros(T // 2 + 1, complex)
        for b in range(W.shape[0]):
            x = np.zeros((C, T))
            for c in range(C):
                np.add.at(x[c], delay[amb], g[amb, b] * Y[amb, c])
            spec += np.fft.rfft(x, axis=-1) * W[b][None, :]
            if split_direct:
                p = np.zeros(T)
                np.add.at(p, delay[keep & dmask], g[keep & dmask, b])
                pspec += np.fft.rfft(p) * W[b]
        ir = np.fft.irfft(spec, T, axis=-1)
        if split_direct:
            return ir, arr, np.fft.irfft(pspec, T)
        return ir, arr


def to_listener_angles(dvec):
    """도착 방향 벡터 → (방위, 고각) 도. 정면 = -x(무대), 왼쪽 = +."""
    az = np.degrees(np.arctan2(-dvec[..., 1], -dvec[..., 0]))
    el = np.degrees(np.arctan2(dvec[..., 2], np.hypot(dvec[..., 0], dvec[..., 1])))
    return az, el


def summary(cfg=None, rt60_500=2.0, max_order=2, q=None):
    """PA 좌/우 → 중앙 좌석 초기 반사 요약: 경로 수, 직접음 대비 큰 반사 목록(500 Hz).

    q: PA 대역별 지향 계수. 기본은 venue.DEFAULT_VENUE["pa_q"] (반사음을 1/sqrt(Q)로 줄인다).
    """
    from .venue import DEFAULT_VENUE
    q = DEFAULT_VENUE["pa_q"] if q is None else q
    cfg = cfg or geo.load_arena()
    mesh = geo.build_mesh(cfg)
    liner, _, _ = geo.calibrate_roof(mesh, rt60_500)
    model = ImageSourceModel(mesh, liner=liner)
    out = {"roof_liner_fraction": round(float(liner), 3), "sources": {}}
    for key in ("pa_left", "pa_right"):
        arr = model.arrivals(cfg[key], cfg["seat"], max_order)
        g = model.band_gains(arr, q)[:, geo.I500]
        d0 = arr["dist"][arr["order"] == 0]
        ref = g[arr["order"] == 0][0] if len(d0) else g.max()
        az, el = to_listener_angles(arr["first_dir"])
        names = [[mesh.material[np.where(model.group == p)[0][0]] if p >= 0 else "" for p in row]
                 for row in arr["planes"]]
        rows = []
        for k in np.argsort(-g)[:8]:
            rows.append({
                "order": int(arr["order"][k]),
                "delay_ms": round(float((arr["dist"][k] - arr["dist"][0]) / C_SOUND * 1000), 1),
                "level_db_re_direct": round(float(20 * np.log10(g[k] / ref)), 1),
                "az_deg": round(float(az[k])), "el_deg": round(float(el[k])),
                "surfaces": [n for n in names[k] if n],
            })
        out["sources"][key] = {
            "paths": {str(o): int(np.sum(arr["order"] == o)) for o in range(max_order + 1)},
            "strongest_500hz": rows,
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="arena360.ism", description="PA → 중앙 좌석 초기 반사(이미지 소스) 요약")
    ap.add_argument("--arena", help="형상 설정 JSON (geometry.DEFAULT_ARENA 키 덮어쓰기)")
    ap.add_argument("--rt60", type=float, default=1.8, help="지붕 보정에 쓸 500 Hz 만석 RT60 (s)")
    ap.add_argument("--order", type=int, default=2, help="최대 반사 차수 (기본 2)")
    a = ap.parse_args(argv)
    cfg = geo.load_arena(json.load(open(a.arena, encoding="utf-8")) if a.arena else None)
    print(json.dumps(summary(cfg, a.rt60, a.order), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
