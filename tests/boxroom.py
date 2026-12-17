"""테스트 기준값: 직육면체 방의 해석적 이미지 소스 (ism·raytrace 검증용)."""
import numpy as np


def image_sources(dim, src, max_order):
    """[0, Lx]×[0, Ly]×[0, Lz] 방에서 src의 이미지 소스 위치 (n, 3)와 각 반사 횟수 (n,)."""
    pos, refl = [], []
    rng_n = range(-max_order, max_order + 1)
    axes = []
    for L, s in zip(dim, src):
        axes.append([((1 - 2 * p) * s + 2 * n * L, abs(n - p) + abs(n)) for n in rng_n for p in (0, 1)
                     if abs(n - p) + abs(n) <= max_order])
    for x, kx in axes[0]:
        for y, ky in axes[1]:
            for z, kz in axes[2]:
                if kx + ky + kz <= max_order:
                    pos.append((x, y, z))
                    refl.append(kx + ky + kz)
    return np.array(pos), np.array(refl)
