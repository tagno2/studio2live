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
    ap.add_argument("--rt60", type=float, default=2.3, help="500 Hz 잔향 시간 (s, 계획 범위 2.0~2.7, 기본 2.3)")
    ap.add_argument("--wet", type=float, default=1.0, help="반사·잔향 레벨 배율 (명료도 조절, 기본 1.0)")
    ap.add_argument("--width", type=float, default=0.75, help="PA 스테레오 폭 (1 = 원본, 기본 0.75)")
    ap.add_argument("--no-crowd", action="store_true", help="관객 소리 끄기")
    ap.add_argument("--crowd-file", help="환호·박수 녹음 wav (상업 이용이 확인된 소재만). 없으면 합성")
    ap.add_argument("--crowd-db", type=float, default=-6.0, help="곡 끝 환호 레벨, 곡 RMS 대비 dB (기본 -6)")
    ap.add_argument("--pre", type=float, default=4.0, help="곡 시작 전 환호 구간 초 (기본 4)")
    ap.add_argument("--post", type=float, default=8.0, help="곡 끝 후 잔향·환호 구간 초 (기본 8)")
    ap.add_argument("--lufs", type=float, default=-14.0, help="목표 라우드니스 (기본 -14 LUFS)")
    ap.add_argument("--true-peak", type=float, default=-1.0, help="트루피크 상한 dBTP (기본 -1)")
    ap.add_argument("--ir", help="외부 AmbiX(ACN/SN3D) 공연장 IR wav. 지정 시 시뮬레이션 대신 사용")
    ap.add_argument("--venue", help="공연장 설정 JSON (venue.DEFAULT_VENUE 키 덮어쓰기)")
    ap.add_argument("--seed", type=int, default=7, help="난수 시드 (같은 시드 = 같은 결과)")
    a = ap.parse_args(argv)

    opt = Options(rt60=a.rt60, wet=a.wet, width=a.width, crowd=not a.no_crowd, crowd_db=a.crowd_db,
                  crowd_file=a.crowd_file, pre=a.pre, post=a.post, lufs=a.lufs, true_peak=a.true_peak,
                  ir_file=a.ir, seed=a.seed,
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
