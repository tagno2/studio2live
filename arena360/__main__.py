"""CLI: python -m arena360 in.wav out.wav [옵션]"""
import argparse
import json
import sys

from .dsp import load_stereo, write_wav
from .pipeline import Options, render


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="arena360",
        description="스튜디오 스테레오 믹스 wav → 15,000석 아레나 중앙 좌석 바이노럴 라이브 wav")
    ap.add_argument("input", help="입력 스테레오 믹스 wav (모노는 복제, 48 kHz가 아니면 변환)")
    ap.add_argument("output", help="출력 바이노럴 wav (48 kHz / 24bit)")
    ap.add_argument("--rt60", type=float, default=2.0, help="500 Hz 만석 잔향 시간 (s, 기본 2.0)")
    ap.add_argument("--wet", type=float, default=1.0, help="반사·잔향 레벨 배율 (명료도 조절, 기본 1.0)")
    ap.add_argument("--width", type=float, default=1.0,
                    help="PA 스테레오 폭: 좌우 차이 성분(S) 배율 (1 = 원본, 기본. 0 = 모노)")
    ap.add_argument("--voicing", choices=["auto", "static", "off"], default="auto",
                    help="곡별 라이브 보이싱: auto = 입력 믹스 분석 + 보컬이 나올 때만 보컬 3 kHz를 올리고 좌우 기타 "
                         "3 kHz를 비켜 줌 (기본, 사이드체인 방식), static = 분석한 값을 곡 내내 고정, off = 안 함")
    ap.add_argument("--crowd", action="store_true",
                    help="관객 환호·박수 켜기 (기본 꺼짐: 2026-12-15 사용자 결정, 합성 환호가 기계음처럼 들림)")
    ap.add_argument("--no-crowd", action="store_true", help=argparse.SUPPRESS)   # 예전 옵션 호환 (기본이 꺼짐)
    ap.add_argument("--crowd-file", help="환호·박수 녹음 wav (상업 이용이 확인된 소재만). 주면 관객 켜짐")
    ap.add_argument("--crowd-db", type=float, default=-6.0, help="곡 끝 환호 레벨, 곡 RMS 대비 dB (기본 -6)")
    ap.add_argument("--pre", type=float, help="곡 시작 전 구간 초 (기본: 관객 켜면 4, 끄면 0.5)")
    ap.add_argument("--post", type=float, help="곡 끝 후 잔향·환호 구간 초 (기본: 관객 켜면 8, 끄면 4)")
    ap.add_argument("--lufs", type=float, default=-14.0, help="목표 라우드니스 (기본 -14 LUFS)")
    ap.add_argument("--true-peak", type=float, default=-1.0, help="트루피크 상한 dBTP (기본 -1)")
    ap.add_argument("--ir", help="외부 AmbiX(ACN/SN3D) 공연장 IR wav. 지정 시 시뮬레이션 대신 사용")
    ap.add_argument("--venue-model", choices=["arena", "shoebox"], default="arena",
                    help="공연장 모델: arena = 3D 원형 볼 + 이미지 소스 + 레이트레이싱 (기본), "
                         "shoebox = 이전 직육면체 근사 (비교용)")
    ap.add_argument("--pa-model", choices=["array", "point"], default="array",
                    help="arena 전용 PA 모델: array = 라인어레이+서브 지향 패턴 (기본), point = 점음원 + 1/Q 근사")
    ap.add_argument("--rays", type=int, default=100_000,
                    help="arena 레이트레이싱 광선 수, 음원 묶음당 (기본 100,000. 줄이면 빠르지만 잔향이 거칠다)")
    ap.add_argument("--arena", help="3D 형상 설정 JSON (geometry.DEFAULT_ARENA 키 덮어쓰기)")
    ap.add_argument("--venue", help="슈박스 공연장 설정 JSON (venue.DEFAULT_VENUE 키 덮어쓰기)")
    ap.add_argument("--no-seat-eq", action="store_true",
                    help="arena+array에서 시스템 튜닝(공기 흡수 보정 + 좌석 측정 EQ) 끄기 (비교용)")
    ap.add_argument("--hrtf", default="ku100",
                    help="HRTF: ku100 = Neumann KU100 더미헤드 실측 (기본, 처음 실행 때 내려받음, CC BY 3.0. "
                         "못 받으면 sphere로 대신), sphere = 구형 머리 모델, 또는 SOFA 파일 경로")
    ap.add_argument("--seed", type=int, default=7, help="난수 시드 (같은 시드 = 같은 결과)")
    a = ap.parse_args(argv)

    crowd = (a.crowd or bool(a.crowd_file)) and not a.no_crowd
    pre = a.pre if a.pre is not None else (4.0 if crowd else 0.5)
    post = a.post if a.post is not None else (8.0 if crowd else 4.0)
    opt = Options(rt60=a.rt60, wet=a.wet, width=a.width, voicing=a.voicing, crowd=crowd, crowd_db=a.crowd_db,
                  crowd_file=a.crowd_file, pre=pre, post=post, lufs=a.lufs, true_peak=a.true_peak,
                  ir_file=a.ir, seed=a.seed, venue_model=a.venue_model, pa_model=a.pa_model,
                  rays=a.rays, hrtf=a.hrtf, seat_eq=not a.no_seat_eq,
                  arena_overrides=json.load(open(a.arena, encoding="utf-8")) if a.arena else {},
                  venue_overrides=json.load(open(a.venue, encoding="utf-8")) if a.venue else {})
    try:
        mix = load_stereo(a.input)
    except ValueError as e:
        sys.exit(str(e))
    y, _ = render(mix, opt)
    write_wav(a.output, y)
    print(f"[출력] {a.output}")


if __name__ == "__main__":
    main()
