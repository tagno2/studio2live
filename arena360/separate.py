"""보컬 분리 (단독 도구, 변환 파이프라인에서는 쓰지 않음).

python -m arena360.separate mix.wav vocal.wav --inst inst.wav     # pip install -e .[separate] 필요

2026-12-26 사용자 결정으로 보컬 실사화는 삭제하고 분리만 남겼다. 어디에 쓸지는 추후 검토 사항이다 (CLAUDE.md "아직 안 한 것").
분리 모델은 Mel-Band RoFormer 보컬 전용(Kim, audio-separator `vocals_mel_band_roformer.ckpt`, 보컬 SDR 12.6 dB).
2026-12-20 사용자 청감: MDX-Net Voc_FT(10.2 dB)·Demucs htdemucs_ft(10.8 dB)는 분리 보컬에 다른 악기가 많이 섞이고,
Mel-Band RoFormer는 깔끔함 (반주 쪽에 작은 보컬 잔여물은 남음). CPU 4코어에서 곡 길이의 약 3배 걸린다.
BS-RoFormer(12.1 dB)는 차이가 작고 CPU에서 훨씬 느려 기본으로 안 쓴다. 반주는 모델 출력 대신 `믹스 − 보컬`로 만든다.
"""
import argparse
import os
import tempfile

import numpy as np
from scipy.signal import resample_poly

from .dsp import FS, load_stereo, write_wav

MODEL = "vocals_mel_band_roformer.ckpt"
MODEL_DIR = os.path.join(os.path.expanduser("~"), ".cache", "arena360", "separator")


def separate_vocals(mix, model=MODEL, model_dir=None, log=print):
    """스테레오 믹스 (2, N) @48k → 분리 보컬 (2, N) @48k.

    audio-separator가 없으면 설치 방법을 알려 주고 멈춘다 (`pip install -e .[separate]`).
    모델은 처음 실행 때 model_dir(기본 ~/.cache/arena360/separator)로 내려받는다.
    """
    try:
        from audio_separator.separator import Separator
    except ImportError as e:      # pragma: no cover - 선택 의존성
        raise RuntimeError("보컬 분리에는 audio-separator가 필요합니다: pip install -e .[separate]") from e
    import soundfile as sf
    model_dir = model_dir or MODEL_DIR
    os.makedirs(model_dir, exist_ok=True)
    n = mix.shape[1]
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "mix.wav")
        write_wav(src, mix)
        log(f"[보컬 분리] {model} (CPU에서 곡 길이의 약 3배 걸림)")
        sep = Separator(model_file_dir=model_dir, output_dir=tmp, output_format="WAV", log_level=30)
        sep.load_model(model)
        # 모델마다 스템 이름이 다르다 (Vocals/Instrumental, vocals/other). 보컬 파일 이름을 고정해서 찾는다
        names = {k: "sep_voc" for k in ("Vocals", "vocals")}
        names.update({k: "sep_rest" for k in ("Instrumental", "instrumental", "Other", "other")})
        files = sep.separate(src, custom_output_names=names)
        path = next(os.path.join(tmp, os.path.basename(f)) for f in files if "sep_voc" in os.path.basename(f))
        v, sr = sf.read(path, always_2d=True)
    v = v.T.astype(np.float64)
    if v.shape[0] == 1:
        v = np.vstack([v, v])
    if sr != FS:
        g = np.gcd(int(sr), FS)
        v = resample_poly(v, FS // g, int(sr) // g, axis=1)
    if v.shape[1] < n:
        v = np.pad(v, ((0, 0), (0, n - v.shape[1])))
    return v[:, :n]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="arena360.separate", description="스테레오 믹스에서 보컬을 AI로 분리")
    ap.add_argument("input", help="입력 스테레오 믹스 wav")
    ap.add_argument("vocal", help="분리 보컬을 저장할 wav (48 kHz / 24bit)")
    ap.add_argument("--inst", help="반주(믹스 − 보컬)도 이 경로에 저장")
    ap.add_argument("--model", default=MODEL, help=f"audio-separator 모델 파일 이름 (기본 {MODEL})")
    a = ap.parse_args(argv)
    mix = load_stereo(a.input)
    vocal = separate_vocals(mix, model=a.model)
    write_wav(a.vocal, vocal)
    print(f"[출력] {a.vocal}")
    if a.inst:
        inst = mix - vocal
        if np.max(np.abs(inst)) > 1.0:      # 보컬을 빼면 피크가 0 dBFS를 넘을 수 있고, 24bit 저장에서 잘린다
            print("[주의] 반주 피크가 0 dBFS를 넘어 저장할 때 잘립니다")
        write_wav(a.inst, inst)
        print(f"[출력] {a.inst}")


if __name__ == "__main__":
    main()
