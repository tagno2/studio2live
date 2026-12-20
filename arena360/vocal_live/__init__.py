"""보컬 실사화 (`--vocal-live`): 스튜디오 보컬을 지금 라이브 창법에 가깝게.

2026-12-17 사용자와 정한 처리 (근거는 Official髭男dism 스튜디오/라이브 4쌍 비교):
1. 보컬 분리 (separate.py): 스템을 주면 그걸, 아니면 Mel-Band RoFormer로 분리. 반주 = 믹스 − 보컬.
2. 질감 (texture.py): 포먼트 −6%, 몸통 200~500 Hz +3 dB. 재합성 없음.
3. 숨 (breath.py): 기존 숨만 +2 dB. 새로 넣지 않음. 숨 후보는 음정 추적(f0.py)·음 나누기(notes.py)로 찾은 음 사이 구간.
하지 않는 것: 피치(음정 어긋남·비브라토), 스쿱·끝 처짐, 마이크 거리 효과, 숨 섞임·포화, 센 컴프,
애드립·페이크 생성, 목소리 합성. 멤버 코러스는 그대로 둔다(분리 보컬에 섞여 있으면 같이 처리됨).
피치는 2026-12-18 사용자 결정으로 뺐다: 보컬만 가변 지연으로 음정을 바꾸면 반주 쪽에 남은 분리 잔여물과 겹쳐
플랜저처럼 꿀렁거렸다 (피치 보컬 단독은 괜찮고 믹스에서만 꿀렁임).
모든 효과를 끄면 출력은 입력 믹스와 표본 단위로 같다 (널 테스트). 난수를 쓰지 않는다.
"""
from dataclasses import dataclass

import numpy as np

from ..dsp import FS
from . import breath, notes as notes_mod, texture


@dataclass
class VocalLiveOptions:
    stem: str | None = None        # 보컬 스템 wav (없으면 AI 분리)
    sep_model: str | None = None   # 분리 모델 파일 이름 (None = separate.MODEL, Mel-Band RoFormer)
    formant_k: float = 0.94        # 포먼트 배율 (1 = 끔)
    body_scale: float = 1.5        # 몸통 EQ 배율 (0 = 끔, 1.5 = 200~500 Hz +3 dB)
    breath_db: float = 2.0         # 기존 숨 증폭 (0 = 끔)
    f0_method: str = "auto"        # "auto" (torchcrepe 있으면 crepe, 없으면 yin), "crepe", "yin"


def process_vocal(vocal, opt: VocalLiveOptions, log=print):
    """분리된 보컬 (2, N) @48k → 처리한 보컬 (2, N), 보고 dict."""
    rep = {}
    nts, n_frames = [], int(np.ceil(vocal.shape[1] / FS * notes_mod.FR)) + 1
    if opt.breath_db != 0:
        from .f0 import track
        f0, voiced = track(vocal.mean(axis=0), FS, method=opt.f0_method, log=log)
        n_frames = len(f0)
        nts = notes_mod.segment(f0, voiced)
        rep["voiced_s"] = round(float(voiced.sum() / notes_mod.FR), 1)
        rep["notes"] = len(nts)
        log(f"[보컬 음정] 유성 {rep['voiced_s']} s, 음 {len(nts)}개")
    # 숨 후보는 처리 전 보컬에서 찾는다
    bmask = breath.breath_mask(vocal, nts, n_frames) if opt.breath_db != 0 else np.zeros(n_frames, bool)

    v = texture.apply(vocal, opt.formant_k, opt.body_scale)
    log(f"[보컬 질감] 포먼트 ×{opt.formant_k:.2f}, 몸통 EQ ×{opt.body_scale:.1f}")

    v, bsec = breath.apply(v, bmask, opt.breath_db)
    rep["breath_s"] = round(bsec, 1)
    log(f"[숨소리] 후보 {bsec:.1f} s에 {opt.breath_db:+.1f} dB")
    return v, rep


def process(mix, opt: VocalLiveOptions, log=print, separate=None):
    """스테레오 믹스 (2, N) @48k → 보컬 실사화한 믹스 (2, N), 보고 dict.

    separate: 테스트용으로 분리 함수를 바꿔 끼울 수 있다 (기본 separate.separate_vocals).
    """
    from . import separate as sep
    n = mix.shape[1]
    if opt.stem:
        vocal = sep.load_stem(opt.stem, n)
        log(f"[보컬] 스템 사용: {opt.stem}")
    else:
        if separate is not None:
            vocal = separate(mix, log=log)
        else:
            vocal = sep.separate_vocals(mix, model=opt.sep_model or sep.MODEL, log=log)
    v, rep = process_vocal(vocal, opt, log=log)
    # (믹스 − 보컬) + 처리 보컬 = 믹스 + (처리 보컬 − 보컬). 이 순서로 더해야 효과를 다 끄면 표본 단위로 원본과 같다.
    return mix + (v - vocal), rep
