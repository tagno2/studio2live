"""합성 테스트 음원 (밴드 느낌의 스테레오 믹스). 저작권 걱정 없는 개발·회귀 테스트용.

python -m arena360.testsignal test_mix.wav --seconds 12
"""
import argparse

import numpy as np

from .dsp import FS, apply_sos, rbj, write_wav


def band_mix(seconds=12.0, bpm=120, seed=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    beat = 60 / bpm
    L, R = np.zeros(n), np.zeros(n)

    def hit(sig, start, l, r):
        a = int(start * FS)
        m = min(len(sig), n - a)
        if m > 0:
            L[a:a + m] += sig[:m] * l
            R[a:a + m] += sig[:m] * r

    tk = np.arange(int(0.4 * FS)) / FS
    kick = np.sin(2 * np.pi * (50 * tk + 60 * (1 - np.exp(-tk / 0.03)) * 0.03)) * np.exp(-tk / 0.12)
    ts = np.arange(int(0.25 * FS)) / FS
    snare = (apply_sos([rbj("hp", 300)], rng.standard_normal(ts.size)) * 0.6
             + np.sin(2 * np.pi * 190 * ts)) * np.exp(-ts / 0.07)
    th = np.arange(int(0.06 * FS)) / FS
    hat = apply_sos([rbj("hp", 7000)], rng.standard_normal(th.size)) * np.exp(-th / 0.015)
    chords = [(110.0, 138.6, 164.8), (98.0, 123.5, 146.8), (87.3, 110.0, 130.8), (98.0, 123.5, 146.8)]

    n_beats = int(seconds / beat)
    for b in range(n_beats):
        s = b * beat
        hit(kick, s, 0.9, 0.9) if b % 2 == 0 else hit(snare, s, 0.6, 0.6)
        hit(hat, s, 0.15, 0.3)
        hit(hat, s + beat / 2, 0.1, 0.25)
    # 베이스 + 기타풍 코드 (스튜디오처럼 넓게 패닝)
    for bar in range(int(np.ceil(n_beats / 4))):
        a, b_ = int(bar * 4 * beat * FS), min(n, int((bar + 1) * 4 * beat * FS))
        if a >= n:
            break
        tt = t[a:b_] - t[a]
        root, third, fifth = chords[bar % 4]
        bass = np.tanh(2 * np.sin(2 * np.pi * root / 2 * tt)) * 0.35 * np.exp(-tt / 2.0)
        L[a:b_] += bass
        R[a:b_] += bass
        gtr = sum(np.sign(np.sin(2 * np.pi * f * 2 * tt)) for f in (root, third, fifth)) * 0.05
        gtr = apply_sos([rbj("lp", 3000)], gtr) * np.exp(-tt / 1.2)
        L[a:b_] += gtr * 0.9
        R[a:b_] += gtr * 0.2
        lead = np.sin(2 * np.pi * fifth * 4 * tt + 0.3 * np.sin(2 * np.pi * 5 * tt)) * 0.08
        L[a:b_] += lead * 0.3
        R[a:b_] += lead * 0.8
    x = np.vstack([L, R])
    # 마지막 0.5초 페이드아웃
    f = int(0.5 * FS)
    x[:, -f:] *= np.linspace(1, 0, f)
    return x / np.max(np.abs(x)) * 0.89


def main():
    ap = argparse.ArgumentParser(description="합성 밴드 테스트 음원 생성")
    ap.add_argument("output")
    ap.add_argument("--seconds", type=float, default=12.0)
    a = ap.parse_args()
    write_wav(a.output, band_mix(a.seconds))
    print(a.output)


if __name__ == "__main__":
    main()
