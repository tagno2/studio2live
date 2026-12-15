"""HRTF 데이터: SOFA 파일 읽기와 기본 HRTF(Neumann KU100) 내려받기.

기본 HRTF (2026-12-15 사용자 요청 "가장 범용성 높은 소스"):
  TH Köln, "Spherical Far-Field HRIR Compilation of the Neumann KU100" (Bernschütz 2013),
  HRIR_L2702.sofa — 2702점 Lebedev 격자, 전체 구면, 48 kHz, 128탭. 라이선스는 zenodo 페이지에 CC BY 3.0,
  파일 메타데이터에 "CC 3.0 BY-SA"로 적혀 있다 (출처 표시 필요, 보수적으로는 동일 조건 변경 허락도 지킨다).
  https://zenodo.org/records/3928297

특정인이 아닌 표준 더미헤드라 개인차에 대해 무난하고, 앰비소닉 바이노럴 도구들이 기본값으로 많이 쓴다.
파일은 저장소에 넣지 않고 처음 쓸 때 캐시 폴더(~/.cache/arena360)에 내려받는다.
"""
import os
import urllib.request
from pathlib import Path

import numpy as np

KU100_NAME = "HRIR_L2702.sofa"
KU100_URL = "https://zenodo.org/records/3928297/files/HRIR_L2702.sofa?download=1"
KU100_CREDIT = ("Neumann KU100 HRIR: B. Bernschütz, TH Köln, \"A Spherical Far Field HRIR/HRTF "
                "Compilation of the Neumann KU 100\" (AIA-DAGA 2013), CC BY(-SA) 3.0, doi:10.5281/zenodo.3928297")


def cache_dir():
    return Path(os.environ.get("ARENA360_CACHE", Path.home() / ".cache" / "arena360"))


def ku100_path(download=True, log=None):
    """KU100 SOFA 파일 경로. 환경 변수 ARENA360_HRTF > 캐시 > 내려받기 순. 없으면 None."""
    env = os.environ.get("ARENA360_HRTF")
    if env and Path(env).is_file():
        return Path(env)
    p = cache_dir() / KU100_NAME
    if p.is_file():
        return p
    if not download:
        return None
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        if log:
            log(f"[HRTF] KU100 내려받는 중: {KU100_URL}")
        with urllib.request.urlopen(KU100_URL, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(p)
        return p
    except Exception as e:                     # 네트워크 막힘 등 → 호출한 쪽이 대체 모델을 쓴다
        if log:
            log(f"[HRTF] KU100을 내려받지 못함 ({type(e).__name__}). ARENA360_HRTF에 파일 경로를 주거나 "
                f"{p}에 직접 넣으면 된다.")
        return None


def load_sofa(path):
    """SimpleFreeFieldHRIR SOFA → (hrir (M, 2, N), az (M,) 라디안, el (M,) 라디안, fs).

    방향은 SOFA 관례(정면 +x, 왼쪽 +y, 방위 왼쪽 +)로, arena360 청취자 좌표와 같다.
    """
    import h5py
    with h5py.File(path, "r") as f:
        ir = np.asarray(f["Data.IR"], float)
        pos = np.asarray(f["SourcePosition"], float)
        fs = float(np.asarray(f["Data.SamplingRate"]).ravel()[0])
        typ = f["SourcePosition"].attrs.get("Type", b"spherical")
    typ = typ.decode() if isinstance(typ, bytes) else str(typ)
    if typ.lower().startswith("cart"):
        az = np.arctan2(pos[:, 1], pos[:, 0])
        el = np.arctan2(pos[:, 2], np.hypot(pos[:, 0], pos[:, 1]))
    else:
        az, el = np.deg2rad(pos[:, 0]), np.deg2rad(pos[:, 1])
    if ir.shape[1] != 2:
        raise ValueError(f"귀 2개짜리 HRIR이 아님: Data.IR 모양 {ir.shape}")
    return ir, az, el, fs


def write_sofa(path, hrir, az, el, fs):
    """테스트용 최소 SimpleFreeFieldHRIR SOFA 쓰기 (방향은 라디안)."""
    import h5py
    with h5py.File(path, "w") as f:
        f.attrs["Conventions"] = "SOFA"
        f.attrs["SOFAConventions"] = "SimpleFreeFieldHRIR"
        f["Data.IR"] = np.asarray(hrir, float)
        pos = np.c_[np.rad2deg(az), np.rad2deg(el), np.full(len(az), 1.5)]
        d = f.create_dataset("SourcePosition", data=pos)
        d.attrs["Type"] = "spherical"
        d.attrs["Units"] = "degree, degree, metre"
        f["Data.SamplingRate"] = np.array([float(fs)])
