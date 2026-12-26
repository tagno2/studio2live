"""보컬 분리 단독 도구 테스트. 모델·torch 없이 돈다 (분리 함수 대체)."""
import numpy as np

from arena360 import separate
from arena360.dsp import FS, load_stereo, write_wav


def test_cli_writes_vocal_and_mix_minus_vocal(tmp_path, monkeypatch):
    t = np.arange(FS // 10) / FS
    vocal = 0.2 * np.vstack([np.sin(2 * np.pi * 440 * t)] * 2)
    inst = 0.1 * np.vstack([np.sin(2 * np.pi * 110 * t), np.sin(2 * np.pi * 165 * t)])
    src, v, i = (str(tmp_path / f) for f in ("mix.wav", "v.wav", "i.wav"))
    write_wav(src, vocal + inst)
    monkeypatch.setattr(separate, "separate_vocals", lambda mix, model=None: vocal)
    separate.main([src, v, "--inst", i])
    assert np.allclose(load_stereo(v), vocal, atol=1e-6)
    assert np.allclose(load_stereo(i), inst, atol=1e-6)
