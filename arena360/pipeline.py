"""전체 파이프라인: PA 처리 → 공연장 음향 → 관객 → 바이노럴 → 마스터링.

계산 순서 메모: 앰비소닉 디코딩은 선형이므로, 곡 전체를 16채널로 만든 뒤 디코딩하는 대신
공연장 앰비소닉 IR을 먼저 바이노럴로 디코딩(BRIR)하고 곡을 거기에 컨볼루션한다.
결과는 수학적으로 같고 메모리는 8배 적게 든다 (4분 곡 기준 16채널 float64 ≈ 1.5 GB 절약).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from . import binaural
from .ambisonics import ORDER, n_channels
from .crowd import build_crowd
from .dsp import FS, undb
from .master import lufs, master, true_peak_db
from .pa import pa_process


@dataclass
class Options:
    rt60: float = 2.0          # 500 Hz 만석 RT60 목표 (s). 2026-12-15 결정으로 2.3 → 2.0
    wet: float = 1.0           # 반사·잔향 레벨 배율
    width: float = 1.0         # PA 스테레오 폭 (1 = 원본). 2026-12-17: 중앙 좌석은 좌우를 다 들어서 0.75 → 1.0
    voicing: str = "auto"      # 곡별 라이브 보이싱: "auto" (보컬 연동), "static", "off"
    crowd: bool = False        # 2026-12-15 사용자 결정: 합성 환호가 기계음처럼 들려 기본 꺼짐
    crowd_db: float = -6.0     # 곡 끝 환호 레벨 (곡 RMS 대비 dB)
    crowd_file: str | None = None
    pre: float = 4.0           # 곡 시작 전 관객 환호 구간 (s)
    post: float = 8.0          # 곡 끝 후 잔향·환호 구간 (s)
    lufs: float = -14.0
    true_peak: float = -1.0
    ir_file: str | None = None  # 외부 AmbiX IR (지정 시 시뮬레이션 대신)
    pa_model: str = "array"     # "array" = 라인어레이+서브, "point" = 점음원 + 1/Q 근사
    rays: int = 100_000         # 레이트레이싱 광선 수 (음원 묶음당)
    arena_overrides: dict = field(default_factory=dict)   # geometry.DEFAULT_ARENA 덮어쓰기
    seat_eq: bool = True        # array 전용: 공기 흡수 보정 + 좌석 측정 시스템 EQ (2026-12-16)
    hrtf: str = "ku100"         # "ku100" (기본, 못 구하면 sphere), "sphere", 또는 SOFA 파일 경로
    seed: int = 7
    vocal_live: object = None   # vocal_live.VocalLiveOptions (None = 끔). 2026-12-17 보컬 실사화
    vocal_mix_out: str | None = None   # 보컬 실사화만 한 믹스 저장 경로 (확인용)


def _last_active(x, floor_db=-50.0):
    env = uniform_filter1d(np.max(np.abs(x), axis=0), int(0.05 * FS))
    idx = np.where(env > env.max() * undb(floor_db))[0]
    return int(idx[-1]) if idx.size else x.shape[1]


def render(mix, opt: Options, log=print):
    """스테레오 믹스 (2, N) @48k → 바이노럴 마스터 (2, M), 보고용 dict."""
    rng = np.random.default_rng(opt.seed)
    C = n_channels(ORDER)
    arena_rep = None

    # 0) 보컬 실사화 (선택): 분리 보컬에 라이브 질감·피치·숨 → 다시 믹스
    vocal_rep = None
    if opt.vocal_live is not None:
        from .vocal_live import process as vocal_live_process
        # 자식 난수기: 본 rng 흐름을 소비하지 않아 보컬 실사화를 켜도 공연장 IR은 같은 시드면 그대로다
        mix, vocal_rep = vocal_live_process(mix, opt.vocal_live, rng.spawn(1)[0], log=log)
        if opt.vocal_mix_out:
            from .dsp import write_wav
            pk = float(np.max(np.abs(mix)))
            g = 1.0 / pk if pk > 1.0 else 1.0        # 24bit 저장에서 잘리지 않게 (내부 처리는 그대로)
            write_wav(opt.vocal_mix_out, mix * g)
            log(f"[보컬] 실사화 믹스 저장: {opt.vocal_mix_out}" + (f" (피크 넘침 → {20 * np.log10(g):.1f} dB)" if g < 1 else ""))

    # 1) 라이브 PA 처리
    pa = pa_process(mix, width=opt.width, voicing=opt.voicing, log=log)
    N = pa.shape[1]

    # 2) 공연장 음향: PA L/R → 중앙 좌석 3차 앰비소닉 IR
    if opt.ir_file:
        from .dsp import load_any
        ir = load_any(opt.ir_file)
        ir = np.vstack([ir, np.zeros((max(0, C - ir.shape[0]), ir.shape[1]))])[:C]
        irs, delays = [ir, ir], [0, 0]
        log(f"[IR] 외부 앰비소닉 IR 사용: {opt.ir_file}")
    else:
        from . import geometry as geo
        from .ism import to_listener_angles
        from .raytrace import arena_irs
        acfg = geo.load_arena(opt.arena_overrides)
        irs, delays, arena_rep = arena_irs(acfg, opt.rt60, rng, n_rays=opt.rays, log=log,
                                           pa_model=opt.pa_model, wet=opt.wet,
                                           seat_eq=opt.seat_eq)
        seat = np.asarray(acfg["seat"], float)
        for name, key in (("PA L", "pa_left"), ("PA R", "pa_right")):
            d = np.asarray(acfg[key], float) - seat
            az, el = to_listener_angles(d)
            log(f"[음원] {name}: 방위 {az:+.0f}°, 고각 {el:+.0f}°, 거리 {np.linalg.norm(d):.1f} m")
    d0 = max(0, min(delays) - int(0.005 * FS))       # 공통 선행 무음 제거 (5 ms 남김)
    irs = [ir[:, d0:] for ir in irs]
    # arena+array: 메인 직접음은 앰비소닉에서 빠져 있다 → 원래 HRTF로 따로 렌더링해 더한다
    directs = arena_rep.pop("direct", None) if arena_rep else None
    direct = min(delays) - d0

    # 4) 바이노럴: IR을 먼저 디코딩 (위 메모 참고). 관객(3)보다 먼저 계산해 디코더를 같이 쓴다
    hrtf = binaural.resolve(opt.hrtf, log=log)
    brirs = [binaural.decode(ir, ORDER, hrtf=hrtf) for ir in irs]
    if directs:
        for i, (p, az, el) in enumerate(directs):
            brirs[i] = brirs[i] + binaural.render_direct(p[d0:], az, el, hrtf)
    ear_eq = None
    if opt.seat_eq and arena_rep is not None and opt.pa_model == "array":
        from .pa_array import ear_tuning
        brirs, ear_eq = ear_tuning(brirs, direct)
        log("[튜닝] 귀 기준 좌석 EQ (dB): " + ", ".join(f"{c:.0f} Hz {v:+.1f}" for c, v in ear_eq.items()
                                                  if abs(v) >= 0.5))

    pre, post = int(opt.pre * FS), int(opt.post * FS)
    total = pre + N + post
    out = np.zeros((2, total))
    for s in range(2):
        y = signal.oaconvolve(pa[s][None, :], brirs[s], axes=1)
        m = min(y.shape[1], total - pre)
        out[:, pre: pre + m] += y[:, :m]
    song_start = pre + direct
    song_end = min(pre + direct + _last_active(pa), total)
    song_rms = np.sqrt(np.mean(out[:, song_start:song_end] ** 2))

    # 3) 관객 (앰비소닉으로 배치 → 같은 디코더로 바이노럴)
    if opt.crowd:
        rec = None
        if opt.crowd_file:
            from .dsp import load_any
            rec = load_any(opt.crowd_file)
            log(f"[관객] 녹음 사용: {opt.crowd_file}")
        # 관객 잔향 길이: 아레나 레이트레이싱 대역별 RT60의 중앙값 (외부 IR이면 --rt60)
        crowd_rt = float(np.median(arena_rep["rt60_raytrace"])) if arena_rep else opt.rt60
        segs = build_crowd(total, song_start, song_end, crowd_rt, rng, recording=rec)
        dec = [(a, binaural.decode(s, ORDER, hrtf=hrtf)) for a, s in segs]
        ref = next((b for a, b in dec if a == song_end), dec[-1][1] if dec else None)
        if ref is not None:
            ref_rms = np.sqrt(np.mean(ref[:, : 5 * FS] ** 2)) + 1e-12
            k = song_rms * undb(opt.crowd_db) / ref_rms
            for a, b in dec:
                m = min(b.shape[1], total - a)
                out[:, a: a + m] += b[:, :m] * k

    fade = min(FS, total)
    out[:, -fade:] *= np.linspace(1, 0, fade)[None, :]

    # 5) 마스터링
    y = master(out, opt.lufs, opt.true_peak)
    rep = {
        "venue_model": "ir_file" if opt.ir_file else "arena",
        "arena": arena_rep,
        "vocal_live": vocal_rep,
        "ear_eq_db": {f"{c:.0f}": round(float(v), 1) for c, v in ear_eq.items()} if ear_eq else None,
        "hrtf": "sphere" if hrtf == "sphere" else "sofa:" + hrtf.split("/")[-1],
        "rt60_500": float(arena_rep["rt60_raytrace"][3]) if arena_rep else opt.rt60,
        "song_start_s": song_start / FS,
        "song_end_s": song_end / FS,
        "lufs": float(lufs(y)),
        "true_peak_db": true_peak_db(y),
        "seconds": y.shape[1] / FS,
    }
    log(f"[마스터] {rep['lufs']:.1f} LUFS, 트루피크 {rep['true_peak_db']:.2f} dBTP, 길이 {rep['seconds']:.1f}s")
    return y, rep
