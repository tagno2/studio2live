"""음 단위 나누기와 음별 특징 (비교 측정 vocal_compare.py와 같은 규칙).

- 유성 구간 안에서 앞뒤 50 ms 중앙값이 80센트 넘게 바뀌면 새 음, 100 ms 미만은 버림.
- 비브라토: 400 ms 이상 음의 가운데(15~95%)에서 2차 추세를 빼고 3.5~8.5 Hz 비중 > 0.5, 흔들림 표준편차 > 8센트.
"""
from dataclasses import dataclass

import numpy as np

FR = 100.0          # 프레임/초 (f0.HOP = 10 ms)


@dataclass
class Note:
    s: int              # 시작 프레임
    e: int              # 끝 프레임 (미포함)
    pitch: float        # 안정 음정 (센트, A4=440 Hz 기준 상대)
    vibrato: bool

    @property
    def dur(self):
        return (self.e - self.s) / FR


def hz_to_cents(f0):
    return 1200 * np.log2(np.maximum(f0, 1e-6) / 440.0)


def _has_vibrato(seg):
    L = len(seg)
    if L < 40:
        return False
    core = seg[int(L * 0.15): int(L * 0.95)]
    t = np.arange(len(core))
    d = core - np.polyval(np.polyfit(t, core, 2), t)
    sp = np.abs(np.fft.rfft(d * np.hanning(len(d)), 1024)) ** 2
    fr = np.fft.rfftfreq(1024, 1 / FR)
    reg = sp[(fr >= 3.5) & (fr <= 8.5)].sum() / (sp[(fr >= 1.0) & (fr <= 15)].sum() + 1e-12)
    return bool(reg > 0.5 and np.std(d) > 8)


def segment(f0, voiced, min_len=10):
    c = hz_to_cents(f0)
    v = np.asarray(voiced, bool)
    n = len(c)
    notes = []
    i = 0
    while i < n:
        if not v[i]:
            i += 1
            continue
        j = i
        while j < n and v[j]:
            j += 1
        cuts = [i]
        k = i + 5
        while k < j - 5:
            if abs(np.median(c[k:k + 5]) - np.median(c[k - 5:k])) > 80 and k - cuts[-1] >= min_len:
                cuts.append(k)
                k += 5
            else:
                k += 1
        cuts.append(j)
        for s, e in zip(cuts[:-1], cuts[1:]):
            if e - s >= min_len:
                seg = c[s:e]
                L = e - s
                mid = seg[L // 4: L - L // 4] if L >= 8 else seg
                notes.append(Note(s, e, float(np.median(mid)), _has_vibrato(seg)))
        i = j
    return notes
