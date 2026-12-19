"""보컬 분리.

2026-12-17 사용자 결정: 보컬 실사화를 켜면 AI 보컬 분리가 기본, 밴드가 보컬 스템을 주면 그걸 쓴다.
분리 모델은 MDX-Net UVR-MDX-NET-Voc_FT (audio-separator). CPU에서 BS-RoFormer는 곡 길이의 약 15배가
걸려 기본에서 뺐다. 반주는 따로 받지 않고 `믹스 − 보컬`로 만든다 (__init__.process 참고).
"""
import os
import tempfile

import numpy as np
from scipy.signal import resample_poly

from ..dsp import FS, load_stereo, write_wav

MODEL = "UVR-MDX-NET-Voc_FT.onnx"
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
        log(f"[보컬 분리] {model} (CPU에서 곡 길이의 1~2배 걸림)")
        sep = Separator(model_file_dir=model_dir, output_dir=tmp, output_format="WAV", log_level=30)
        sep.load_model(model)
        files = sep.separate(src, custom_output_names={"Vocals": "vocals", "Instrumental": "inst"})
        path = next(os.path.join(tmp, os.path.basename(f)) for f in files if "vocals" in os.path.basename(f))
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
