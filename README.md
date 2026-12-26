# studio2live (arena360)

밴드 스튜디오 스테레오 믹스 wav를 15,000석급 실내 아레나(KSPO돔급) 플로어 중앙 좌석에서 듣는
라이브 음원으로 바꿔 헤드폰용 바이노럴 wav로 내보냅니다. 계획: [docs/plan.md](docs/plan.md)

> 공연장은 실측이 아니라 시뮬레이션이고, HRTF는 Neumann KU100 더미헤드 실측 데이터입니다.

## 설치

Python 3.10 이상.

```bash
pip install -e .[dev]
```

또는 (Colab 등) 저장소 폴더에서:

```bash
pip install -r requirements.txt
```

## 사용

```bash
python -m arena360 input.wav output.wav
```

| 옵션 | 기본 | 설명 |
|---|---|---|
| `--rt60` | 2.0 | 500 Hz 만석 잔향 시간(초, 무대 위 무지향 음원 기준). 3D 아레나 모델이 낼 수 있는 최대는 약 2.0~2.2 s |
| `--pa-model` | array | `array` = 라인어레이·서브 지향 패턴, `point` = 점음원 + 평균 지향 계수 1/Q |
| `--rays` | 100000 | 레이트레이싱 광선 수(음원 묶음당). 기본값으로 4코어에서 약 1분 반 |
| `--wet` | 1.0 | 반사·잔향 양. 보컬이 묻히면 낮춘다 |
| `--width` | 1.0 | PA 스테레오 폭: 좌우 차이 성분 배율 (1 = 원본, 0 = 모노) |
| `--voicing` | auto | 곡별 라이브 보이싱. 입력을 분석해 보컬 존재감·저중역·좌우 기타 비켜 주기를 자동으로 정함. `auto`는 보컬이 나오는 구간에만 보컬 3 kHz를 올리고 좌우 기타 3 kHz를 비켜 줌(간주·솔로에선 기타 그대로), `static`은 곡 내내 고정, `off`로 끔 |
| `--pre` / `--post` | 0.5 / 4 | 곡 앞 구간, 곡 뒤 잔향 구간(초). 관객을 켜면 4 / 8 |
| `--crowd-db` | -6 | 곡 끝 환호 크기 (곡 RMS 대비 dB) |
| `--crowd` | | 관객 환호·박수 켜기 (기본 꺼짐. 합성 환호가 기계음처럼 들려서) |
| `--crowd-file` | | 환호·박수 녹음 wav (상업 이용이 확인된 소재만). 주면 관객이 켜짐 |
| `--lufs` / `--true-peak` | -14 / -1 | 마스터 기준 |
| `--ir` | | 외부 AmbiX 공연장 IR (시뮬레이션 대신) |
| `--arena` | | 3D 형상 설정 JSON (`arena360/geometry.py`의 `DEFAULT_ARENA` 키 덮어쓰기) |
| `--no-seat-eq` | | 시스템 튜닝(공기 흡수 보정 + 귀 기준 좌석 EQ) 끄기, 비교용 |
| `--hrtf` | ku100 | `ku100` = Neumann KU100 더미헤드 실측 HRTF + MagLS(처음 실행 때 약 3.4 MB 내려받음), `sphere` = 구형 머리 모델, 또는 SOFA 파일 경로 |
| `--seed` | 7 | 같은 시드면 같은 결과 |

### 보컬 실사화 (선택, `pip install -e .[vocal]`)

스튜디오 보컬을 지금 라이브 창법(허스키하고 소리 위치가 내려온 목소리, 들리는 숨)에
가깝게 바꾼 뒤 공연장 처리로 넘긴다. 피치(음정 어긋남·비브라토)는 넣지 않는다: 분리 보컬만 음정을 바꾸면 반주에 남은 보컬 잔여물과 겹쳐 꿀렁거렸다(2026-12-18 사용자 결정으로 뺌). 기본값은 Official髭男dism 스튜디오/라이브 음원 4쌍 비교와 청감 매칭으로 정했다.

| 옵션 | 기본 | 설명 |
|---|---|---|
| `--vocal-live` | | 켜기. 보컬을 AI로 분리(Mel-Band RoFormer, 처음 실행 때 약 900 MB 모델 내려받음, CPU에서 곡 길이의 약 3배)하고 반주 = 믹스 − 보컬 |
| `--vocal-sep-model` | Mel-Band RoFormer | 분리 모델 파일 이름 (audio-separator 모델) |
| `--vocal-stem` | | 보컬 스템 wav. 주면 분리 대신 사용 (자동으로 켜짐) |
| `--vocal-formant` | 0.94 | 포먼트 배율 (−6%, 1 = 끔) |
| `--vocal-body` | 1.5 | 몸통 EQ 배율 (200~500 Hz +3 dB, 0 = 끔) |
| `--vocal-breath-db` | 2 | 원래 있는 숨만 키움(dB). 숨을 새로 넣지는 않음 |
| `--vocal-mix-out` | | 보컬 실사화만 한 믹스(공연장 처리 전)를 저장 |

합성 테스트 음원으로 바로 해 보기:

```bash
python -m arena360.testsignal mix.wav --seconds 12
python -m arena360 mix.wav out.wav
```

## 3D 아레나 모델

`arena360/geometry.py`는 KSPO돔 공개 치수(지붕 경간 120 m, 정점 29.4 m)로 원형 볼 메시를 만들고
재질별 면적과 Eyring 잔향을 계산합니다. 객석 단면·플로어 크기는 가정값이라 `--arena` JSON으로 바꿀 수 있습니다.

```bash
python -m arena360.geometry --rt60 2.0 --stl arena.stl --svg section.svg --plan plan.svg
```

![단면](docs/arena_section.svg)

![평면](docs/arena_plan.svg)

초기 반사(2차 이미지 소스, 가시성 검사)는 `arena360/ism.py`가 계산합니다. PA 좌우에서 중앙 좌석까지의
경로 수와 500 Hz 기준 큰 반사(지연, 직접음 대비 레벨, 방향, 반사면)를 보려면:

```bash
python -m arena360.ism --rt60 1.8
```

후기 잔향은 `arena360/raytrace.py`의 방향성 레이트레이싱(numba)으로 계산합니다. 레이트레이싱 RT60과
Eyring 값을 비교하고, 목표 RT60에 맞는 지붕 라이너 비율을 찾으려면:

```bash
python -m arena360.raytrace --rays 200000 --rt60 2.0
```

`raytrace.arena_irs()`가 이미지 소스 초기 반사와 레이트레이싱 잔향을 합친 PA 좌우 3차 앰비소닉 IR을
만들고, `python -m arena360`은 기본으로 이 경로를 씁니다. 지붕 라이너 비율은 무대 위 무지향 측정 음원
(ISO 3382 관례)의 레이트레이싱 T30이 `--rt60`이 되도록 정합니다.

PA는 `arena360/pa_array.py`의 흔한 대형 아레나 배치를 가정합니다.

- 메인: 좌우 각 12박스 J자 라인어레이(꼭대기 약 22 m, 반대편 스탠딩 끝 조준)
- 서브: 메인 바깥에 매단 8박스 서브 좌우 + 무대 앞 바닥 서브 12개(전기 아크 지연), 카디오이드, 모노 급전, 80 Hz 크로스오버
- 튜닝 가정: 각 묶음은 중앙 좌석 방향 직접음이 평탄, 서브는 좌석에서 메인과 시간 정렬

```bash
python -m arena360.pa_array      # 묶음별 위치, 좌석 기준 지향 계수 Q
```

## HRTF와 출처 표시

기본 HRTF는 TH Köln의 Neumann KU100 측정 데이터입니다. 처음 실행할 때 `~/.cache/arena360/HRIR_L2702.sofa`로
내려받고, 인터넷이 막힌 곳에서는 그 파일을 직접 넣거나 `ARENA360_HRTF=/경로/HRIR_L2702.sofa`로 지정하면 됩니다.
파일을 못 찾으면 구형 머리 모델로 대신하고 로그에 알립니다.

> B. Bernschütz, "A Spherical Far Field HRIR/HRTF Compilation of the Neumann KU 100", AIA-DAGA 2013.
> TH Köln. [doi:10.5281/zenodo.3928297](https://zenodo.org/records/3928297).

라이선스는 zenodo 페이지에 CC BY 3.0, 파일 메타데이터에 CC BY-SA 3.0으로 적혀 있습니다. 이 HRTF로 만든
음원을 배포할 때는 위 출처를 함께 적고, HRTF 파일이나 거기서 만든 필터를 배포할 때는 같은 라이선스로 공개하세요.

## 파일 구조

```
studio2live/
├─ arena360/                 변환 패키지 (처리 순서대로)
│  ├─ __main__.py            CLI: python -m arena360 in.wav out.wav
│  ├─ pipeline.py            전체 순서를 묶음: PA → 공연장 → 관객 → 바이노럴 → 마스터
│  ├─ vocal_live/            0단계(선택) 보컬 실사화: 분리, 질감, 숨(음정 추적·음 나누기로 숨 구간 찾기)
│  ├─ pa.py                  1단계 PA 처리: 곡별 보이싱(보컬 연동), 스테레오 폭, EQ, 컴프레서
│  ├─ geometry.py            2단계 공연장 형상: 파라메트릭 3D 원형 볼 메시, 면별 재질, 지붕 흡음 보정
│  ├─ ism.py                 2단계 초기 반사: 이미지 소스법 2차
│  ├─ raytrace.py            2단계 잔향: 방향성 레이트레이싱(numba)
│  ├─ pa_array.py            2단계 스피커: 라인어레이·서브 배치와 지향 패턴, 공기 흡수·귀 기준 좌석 EQ
│  ├─ crowd.py               3단계 관객 환호·박수 (기본 꺼짐), 아레나 RT60으로 확산 잔향
│  ├─ ambisonics.py          3차 앰비소닉 인코딩 공통 함수
│  ├─ hrtf.py                SOFA HRTF 읽기, KU100 내려받기
│  ├─ binaural.py            4단계 바이노럴: MagLS 디코딩, 메인 직접음 HRTF 렌더링
│  ├─ master.py              5단계 마스터링: -14 LUFS, -1 dBTP
│  ├─ dsp.py                 공통 DSP: 필터, wav 입출력
│  ├─ analysis.py            검증 지표: RT60, C80, IACC
│  └─ testsignal.py          저작권 없는 합성 테스트 음원
├─ tests/                    pytest (모듈별 test_*.py, boxroom.py = 직육면체 해석해 기준값)
├─ docs/                     계획 문서(plan.md), 아레나 평면·단면 그림(svg)
├─ CLAUDE.md                 확정 결정과 작업 규칙
├─ pyproject.toml            패키지 정의 (pip install -e .[dev])
└─ requirements.txt          Colab용 의존성 목록 (보컬 실사화는 pip install -e .[vocal] 추가)
```

HRTF 파일(~/.cache/arena360)과 wav 음원은 저장소에 넣지 않습니다.

## 테스트

```bash
python -m pytest -q
```
