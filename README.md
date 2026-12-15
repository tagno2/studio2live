# studio2live (arena360)

밴드 스튜디오 스테레오 믹스 wav를 15,000석급 실내 아레나(KSPO돔급) 플로어 중앙 좌석에서 듣는
라이브 음원으로 바꿔 헤드폰용 바이노럴 wav로 내보냅니다. 계획: [docs/plan.md](docs/plan.md)

> 초안 단계입니다. 공연장은 실측이 아니라 시뮬레이션이고, HRTF는 단순 구형 머리 모델입니다.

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
| `--rt60` | 2.0 | 500 Hz 만석 잔향 시간(초). 3D 아레나 모델이 낼 수 있는 최대는 약 2.1 s |
| `--wet` | 1.0 | 반사·잔향 양. 보컬이 묻히면 낮춘다 |
| `--width` | 0.75 | PA 스테레오 폭 (1 = 원본) |
| `--pre` / `--post` | 4 / 8 | 곡 앞 환호 구간, 곡 뒤 잔향·환호 구간(초) |
| `--crowd-db` | -6 | 곡 끝 환호 크기 (곡 RMS 대비 dB) |
| `--no-crowd` | | 관객 소리 끄기 |
| `--crowd-file` | | 환호·박수 녹음 wav (상업 이용이 확인된 소재만) |
| `--lufs` / `--true-peak` | -14 / -1 | 마스터 기준 |
| `--ir` | | 외부 AmbiX 공연장 IR (시뮬레이션 대신) |
| `--venue` | | 공연장 설정 JSON (`arena360/venue.py`의 `DEFAULT_VENUE` 키 덮어쓰기) |
| `--seed` | 7 | 같은 시드면 같은 결과 |

합성 테스트 음원으로 바로 해 보기:

```bash
python -m arena360.testsignal mix.wav --seconds 12
python -m arena360 mix.wav out.wav
```

## 3D 아레나 형상 (개발 중, 아직 렌더링에 연결 안 됨)

`arena360/geometry.py`는 KSPO돔 공개 치수(지붕 경간 120 m, 정점 29.4 m)로 원형 볼 메시를 만들고
재질별 면적과 Eyring 잔향을 계산합니다. 객석 단면·플로어 크기는 가정값이라 `--arena` JSON으로 바꿀 수 있습니다.

```bash
python -m arena360.geometry --rt60 1.8 --stl arena.stl --svg section.svg --plan plan.svg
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
만듭니다. 아직 `python -m arena360` 렌더링에는 연결하지 않았습니다(4주차).

## 테스트

```bash
python -m pytest -q
```
