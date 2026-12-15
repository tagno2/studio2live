import subprocess
import sys

import numpy as np
import soundfile as sf

from arena360.dsp import FS, write_wav
from arena360.master import lufs, true_peak_db
from arena360.testsignal import band_mix


def test_cli_produces_mastered_binaural_wav(tmp_path):
    src, dst = tmp_path / "mix.wav", tmp_path / "out.wav"
    write_wav(src, band_mix(seconds=4.0))
    subprocess.run([sys.executable, "-m", "arena360", str(src), str(dst), "--pre", "2", "--post", "5",
                    "--rays", "5000"],
                   check=True)
    info = sf.info(dst)
    assert info.samplerate == FS and info.channels == 2 and info.subtype == "PCM_24"
    y, _ = sf.read(dst)
    y = y.T
    assert np.isfinite(y).all()
    assert abs(y.shape[1] / FS - 11.0) < 0.01          # pre 2 + 곡 4 + post 5
    assert abs(lufs(y) - (-14.0)) <= 0.5               # -14 LUFS ±0.5
    assert true_peak_db(y) <= -1.0 + 0.05              # -1 dBTP (24bit 양자화 여유)
    assert np.std(y[0] - y[1]) > 0.01 * np.std(y[0])   # 모노가 아님


def test_rejects_multichannel_input(tmp_path):
    src = tmp_path / "x.wav"
    sf.write(src, np.zeros((FS, 6)), FS)
    r = subprocess.run([sys.executable, "-m", "arena360", str(src), str(tmp_path / "o.wav")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "스테레오" in r.stderr


def test_same_seed_same_output(tmp_path):
    src = tmp_path / "mix.wav"
    write_wav(src, band_mix(seconds=2.0))
    outs = []
    for i in range(2):
        dst = tmp_path / f"o{i}.wav"
        subprocess.run([sys.executable, "-m", "arena360", str(src), str(dst), "--pre", "1", "--post", "3",
                        "--rays", "5000"],
                       check=True, capture_output=True)
        outs.append(sf.read(dst)[0])
    assert np.array_equal(outs[0], outs[1])


def test_shoebox_venue_model_still_works(tmp_path):
    src, dst = tmp_path / "mix.wav", tmp_path / "out.wav"
    write_wav(src, band_mix(seconds=2.0))
    r = subprocess.run([sys.executable, "-m", "arena360", str(src), str(dst), "--pre", "1", "--post", "3",
                        "--venue-model", "shoebox"], check=True, capture_output=True, text=True)
    assert "3D 아레나" not in r.stdout
    y, _ = sf.read(dst)
    assert abs(lufs(y.T) - (-14.0)) <= 0.5


def test_crowd_off_by_default(tmp_path):
    # 2026-12-15 사용자 결정: 관객 기본 꺼짐. 곡 앞 구간은 0.5 s로 거의 무음이어야 한다
    src, dst = tmp_path / "mix.wav", tmp_path / "out.wav"
    write_wav(src, band_mix(seconds=2.0))
    subprocess.run([sys.executable, "-m", "arena360", str(src), str(dst), "--venue-model", "shoebox"],
                   check=True, capture_output=True)
    y, _ = sf.read(dst)
    y = y.T
    assert abs(y.shape[1] / FS - 6.5) < 0.01            # pre 0.5 + 곡 2 + post 4
    lead = y[:, : int(0.08 * FS)]                        # 직접음(약 120 ms) 도착 전
    assert np.max(np.abs(lead)) < 1e-4
