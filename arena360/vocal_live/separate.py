"""보컬 분리.

2026-12-17 사용자 결정: 보컬 실사화를 켜면 AI 보컬 분리가 기본, 밴드가 보컬 스템을 주면 그걸 쓴다.
분리 모델은 Mel-Band RoFormer 보컬 전용(Kim, audio-separator `vocals_mel_band_roformer.ckpt`, 보컬 SDR 12.6 dB).
2026-12-20 사용자 청감: MDX-Net Voc_FT(10.2 dB)·Demucs htdemucs_ft(10.8 dB)는 분리 보컬에 다른 악기가 많이 섞이고,
Mel-Band RoFormer는 깔끔함 (반주 쪽에 작은 보컬 잔여물은 남음). CPU 4코어에서 곡 길이의 약 3배 걸린다.
BS-RoFormer(12.1 dB)는 차이가 작고 CPU에서 훨씬 느려 기본으로 안 쓴다. `--vocal-sep-model`로 바꿀 수 있다. 반주는 따로 받지 않고 `믹스 − 보컬`로 만든다 (__init__.process 참고).
"""
import os
import tempfile

import numpy as np
from scipy.signal import resample_poly

from ..dsp import FS, load_stereo, write_wav

MODEL = "vocals_mel_band_roformer.ckpt"
MODEL_DIR = os.path.join(os.path.expanduser("~"), ".cache", "arena360", "separator")


def load_stem(path, n):
    """밴드가 준 보컬 스템 (스테레오 또는 모노) → (2, n) @48k. 길이는 믹스에 맞춰 자르거나 0으로 채운다."""
    v = load_stereo(path)
    if v.shape[1] < n:
        v = np.pad(v, ((0, 0), (0, n - v.shape[1])))
    return v[:, :n]


def separate_vocals(mix, model=MODEL, model_dir=None, log=print):
    """스테레오 믹스 (2, N) @48k → 분리 보컬 (2, N) @48k.

    audio-separator가 없으면 설치 방법을 알려 주고 멈춘다 (`pip install -e .[vocal]`).
    모델은 처음 실행 때 model_dir(기본 ~/.cache/arena360/separator)로 내려받는다.
    """
    try:
        from audio_separator.separator import Separator
    except ImportError as e:      # pragma: no cover - 선택 의존성
        raise RuntimeError("보컬 분리에는 audio-separator가 필요합니다: pip install -e .[vocal] "
                           "(또는 --vocal-stem으로 보컬 스템을 직접 주세요)") from e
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
