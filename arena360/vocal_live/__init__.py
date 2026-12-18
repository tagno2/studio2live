"""보컬 실사화 (`--vocal-live`): 스튜디오 보컬을 지금 라이브 창법에 가깝게.

2026-12-17 사용자와 정한 처리 (근거는 Official髭男dism 스튜디오/라이브 4쌍 비교):
1. 보컬 분리 (separate.py): 스템을 주면 그걸, 아니면 MDX-Net으로 분리. 반주 = 믹스 − 보컬.
2. 질감 (texture.py): 포먼트 −6%, 몸통 200~500 Hz +3 dB. 재합성 없음.
3. 피치 (pitch.py): 음마다 오프셋 σ 15센트, 고음 롱톤 1/3에 비브라토 ±19센트 7.3 Hz. 가변 지연.
   보컬 스템을 줄 때만 기본으로 켠다. AI 분리 보컬은 반주 쪽에 보컬 잔여물이 남아서, 보컬만 1~10 ms 늦추면
   잔여물과 겹쳐 플랜저처럼 꿀렁거린다 (2026-12-18 사용자 청감: 피치 보컬 단독은 괜찮고 믹스에서만 꿀렁임).
4. 숨 (breath.py): 기존 숨만 +2 dB. 새로 넣지 않음.
하지 않는 것: 스쿱·끝 처짐, 마이크 거리 효과, 숨 섞임·포화, 센 컴프, 애드립·페이크 생성,
목소리 합성. 멤버 코러스는 그대로 둔다(분리 보컬에 섞여 있으면 같이 처리됨).
모든 효과를 끄면 출력은 입력 믹스와 표본 단위로 같다 (널 테스트).
"""
from dataclasses import dataclass

import numpy as np

from ..dsp import FS
from . import breath, notes as notes_mod, pitch, texture


@dataclass
class VocalLiveOptions:
    stem: str | None = None        # 보컬 스템 wav (없으면 AI 분리)
    formant_k: float = 0.94        # 포먼트 배율 (1 = 끔)
    body_scale: float = 1.5        # 몸통 EQ 배율 (0 = 끔, 1.5 = 200~500 Hz +3 dB)
    pitch_cents: float | None = None   # 음별 오프셋 표준편차 (0 = 끔). None = 스템이면 15, AI 분리면 0
    vib_frac: float | None = None      # 비브라토 없는 고음 롱톤 중 비브라토를 더할 비율. None = 스템이면 1/3, 분리면 0
    vib_depth: float = 19.0        # ±센트
    vib_rate: float = 7.3          # Hz
    breath_db: float = 2.0         # 기존 숨 증폭 (0 = 끔)
    f0_method: str = "auto"        # "auto" (torchcrepe 있으면 crepe, 없으면 yin), "crepe", "yin"


PITCH_STEM = (15.0, 1 / 3)     # 스템일 때 기본 (오프셋 σ, 비브라토 비율)


def resolve(opt: VocalLiveOptions, from_stem: bool) -> VocalLiveOptions:
    """None인 피치 옵션을 입력 종류(스템/AI 분리)에 맞춰 채운다."""
    from dataclasses import replace
    pc, vf = PITCH_STEM if from_stem else (0.0, 0.0)
    return replace(opt, pitch_cents=pc if opt.pitch_cents is None else opt.pitch_cents,
                   vib_frac=vf if opt.vib_frac is None else opt.vib_frac)


def process_vocal(vocal, opt: VocalLiveOptions, rng, log=print):
    """분리된 보컬 (2, N) @48k → 처리한 보컬 (2, N), 보고 dict."""
    opt = resolve(opt, from_stem=bool(opt.stem))
    rep = {}
    need_f0 = opt.pitch_cents > 0 or (opt.vib_frac > 0 and opt.vib_depth > 0) or opt.breath_db != 0
    nts, n_frames = [], int(np.ceil(vocal.shape[1] / FS * notes_mod.FR)) + 1
    if need_f0:
        from .f0 import track
        f0, voiced = track(vocal.mean(axis=0), FS, method=opt.f0_method, log=log)
        n_frames = len(f0)
        nts = notes_mod.segment(f0, voiced)
        rep["voiced_s"] = round(float(voiced.sum() / notes_mod.FR), 1)
        log(f"[보컬 음정] 유성 {rep['voiced_s']} s, 음 {len(nts)}개")
    # 숨 후보는 원래 보컬에서 찾는다 (피치 처리 전 타이밍)
    bmask = breath.breath_mask(vocal, nts, n_frames) if opt.breath_db != 0 else np.zeros(n_frames, bool)

    v = texture.apply(vocal, opt.formant_k, opt.body_scale)
    log(f"[보컬 질감] 포먼트 ×{opt.formant_k:.2f}, 몸통 EQ ×{opt.body_scale:.1f}")

    c, prep = pitch.deviation_curve(nts, n_frames, rng, sigma=opt.pitch_cents, vib_frac=opt.vib_frac,
                                    vib_depth=opt.vib_depth, vib_rate=opt.vib_rate)
    v, max_delay = pitch.apply(v, c)
    rep.update(notes=prep["notes"], vibrato_added=prep["vibrato_added"],
               vibrato_candidates=prep["vibrato_candidates"], max_delay_ms=round(max_delay, 1))
    if prep["offsets"]:
        rep["offset_sd_cents"] = round(float(np.std(prep["offsets"])), 1)
    log(f"[보컬 피치] 오프셋 σ {opt.pitch_cents:.0f}센트, 비브라토 추가 {prep['vibrato_added']}"
        f"/{prep['vibrato_candidates']}음, 최대 지연 {max_delay:.1f} ms")

    v, bsec = breath.apply(v, bmask, opt.breath_db)
    rep["breath_s"] = round(bsec, 1)
    log(f"[숨소리] 후보 {bsec:.1f} s에 {opt.breath_db:+.1f} dB")
    return v, rep


def process(mix, opt: VocalLiveOptions, rng, log=print, separate=None):
    """스테레오 믹스 (2, N) @48k → 보컬 실사화한 믹스 (2, N), 보고 dict.

    separate: 테스트용으로 분리 함수를 바꿔 끼울 수 있다 (기본 separate.separate_vocals).
    """
    from . import separate as sep
    n = mix.shape[1]
    if opt.stem:
        vocal = sep.load_stem(opt.stem, n)
        log(f"[보컬] 스템 사용: {opt.stem}")
    else:
        vocal = (separate or sep.separate_vocals)(mix, log=log)
        if opt.pitch_cents is None and opt.vib_frac is None:
            log("[보컬] AI 분리 보컬이라 피치 처리는 기본으로 끔 (잔여물과 겹쳐 꿀렁임). --vocal-pitch로 켤 수 있음")
    v, rep = process_vocal(vocal, opt, rng, log=log)
    # (믹스 − 보컬) + 처리 보컬 = 믹스 + (처리 보컬 − 보컬). 이 순서로 더해야 효과를 다 끄면 표본 단위로 원본과 같다.
    return mix + (v - vocal), rep
