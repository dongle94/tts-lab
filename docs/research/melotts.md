# MeloTTS 연구 문서

> **작성일**: 2026-03-28
> **출처**: GitHub `myshell-ai/MeloTTS`, HuggingFace `myshell-ai`, `docs.myshell.ai`

## 1. 개요

**MeloTTS**는 MyShell.ai와 MIT 연구진이 2024년 2월 공개한 오픈소스 다국어 TTS 라이브러리입니다.
라이선스는 **MIT**이며 상업적 이용이 가능합니다.

- **개발**: MyShell.ai
- **논문**: 별도 논문 없음
- **기반 계열**: VITS → VITS2 → Bert-VITS2 계열의 비자기회귀 모델

### 핵심 특징

- **CPU 실시간 추론** 가능
- **7개 언어 지원**
- **속도 제어**만 제공
- **단일 forward pass**로 오디오 생성
- **보이스 클로닝 없음**

> **MeloTTS vs OpenVoice**: 같은 팀의 다른 제품입니다. MeloTTS는 TTS 품질과 속도에 집중하고, OpenVoice v2는 보이스 클로닝에 집중합니다.

## 2. 아키텍처

**VITS 계열 비자기회귀 모델**입니다.

| 컴포넌트 | 역할 |
|---|---|
| Text Encoder | 음소 처리와 BERT 임베딩 통합 |
| Stochastic Duration Predictor | 발화 길이 결정 |
| Flow Module | 잠재 표현 변환 |
| HiFi-GAN Vocoder | 최종 파형 합성 |

**텍스트 처리 흐름**

1. 문장 분리
2. G2P 변환
3. 성조 추출
4. BERT 임베딩 생성
5. 추론

**사용 BERT 모델**: `bert-base-uncased`, `bert-base-multilingual-uncased`

## 3. 모델 체크포인트

언어별로 별도 체크포인트가 제공되며, 크기는 대략 208MB 수준입니다.

| HuggingFace 저장소 | 언어 코드 | 화자 수 |
|---|---|---|
| `myshell-ai/MeloTTS-English` | `EN` | 5 |
| `myshell-ai/MeloTTS-English-v2` | `EN_V2` | 5 |
| `myshell-ai/MeloTTS-English-v3` | `EN_NEWEST` | 1 |
| `myshell-ai/MeloTTS-Korean` | `KR` | 1 |
| `myshell-ai/MeloTTS-Chinese` | `ZH` | 1 |
| `myshell-ai/MeloTTS-Japanese` | `JP` | 1 |
| `myshell-ai/MeloTTS-French` | `FR` | 1 |

## 4. 링크 모음

| 항목 | URL |
|---|---|
| GitHub | https://github.com/myshell-ai/MeloTTS |
| HuggingFace - 한국어 모델 | https://huggingface.co/myshell-ai/MeloTTS-Korean |
| HuggingFace - 영어 모델 | https://huggingface.co/myshell-ai/MeloTTS-English |
| 온라인 데모 | https://huggingface.co/spaces/mrfakename/MeloTTS |
| 공식 문서 | https://docs.myshell.ai/technology/melotts |
| 설치 가이드 | https://github.com/myshell-ai/MeloTTS/blob/main/docs/install.md |
| 학습 가이드 | https://github.com/myshell-ai/MeloTTS/blob/main/docs/training.md |

## 5. 설치

> **Windows는 공식 미지원**입니다. Docker 또는 WSL 사용을 권장합니다.

### 방법 1: 소스 설치

```bash
git clone https://github.com/myshell-ai/MeloTTS.git
cd MeloTTS

pip install -e .
python -m unidic download
```

### 방법 2: Docker

```bash
git clone https://github.com/myshell-ai/MeloTTS.git
cd MeloTTS
docker build -t melotts .

docker run -it -p 8888:8888 melotts
docker run --gpus all -it -p 8888:8888 melotts
```

실행 후 브라우저에서 `http://localhost:8888`로 접속하면 WebUI를 사용할 수 있습니다.

## 6. 사용법

### 6.1 Python API

```python
from melo.api import TTS

model = TTS(language="KR", device="auto")
speaker_ids = model.hps.data.spk2id

model.tts_to_file(
    text="안녕하세요! 오늘은 날씨가 정말 좋네요.",
    speaker_id=speaker_ids["KR"],
    output_path="output.wav",
    speed=1.0,
)
```

**영어 액센트 예시**

```python
model = TTS(language="EN", device="auto")
speaker_ids = model.hps.data.spk2id

model.tts_to_file("Did you ever hear a folk tale about a giant turtle?",
                  speaker_ids["EN-US"], "en_us.wav", speed=1.0)
model.tts_to_file("Did you ever hear a folk tale about a giant turtle?",
                  speaker_ids["EN-BR"], "en_br.wav", speed=1.0)
```

> **주의**: 첫 실행은 BERT 로딩 때문에 느릴 수 있습니다. 같은 인스턴스를 재사용하면 이후 호출은 훨씬 빠릅니다.

### 6.2 CLI

설치 후 `melo` 또는 `melotts` 명령어를 사용할 수 있습니다.

```bash
melo "안녕하세요" output.wav --language KR
melo "Hello, world!" output.wav --language EN --speaker EN-US
melo "Hello, world!" output.wav --language EN --speaker EN-BR --speed 1.3
melo input.txt output.wav --language KR --file
melo --help
```

### 6.3 WebUI

Docker 실행 시 `http://localhost:8888`에서 Gradio UI를 사용할 수 있습니다.

## 7. 언어별 화자 ID

| 언어 코드 | speaker_id |
|---|---|
| `EN` | `EN-US`, `EN-BR`, `EN_INDIA`, `EN-AU`, `EN-Default` |
| `EN_V2` | `EN-US`, `EN-BR`, `EN_INDIA`, `EN-AU`, `EN-Default` |
| `EN_NEWEST` | `EN-Newest` |
| `KR` | `KR` |
| `ZH` | `ZH` |
| `JP` | `JP` |
| `ES` | `ES` |
| `FR` | `FR` |

## 8. 제어 가능한 파라미터

| 파라미터 | 방법 | 비고 |
|---|---|---|
| 언어 | `TTS(language=...)` | 언어별 체크포인트 분리 |
| 화자/액센트 | `speaker_ids["EN-US"]` 등 | 영어만 다중 화자 |
| 속도 | `speed=1.0` | 주요 프로소디 제어 수단 |
| 디바이스 | `TTS(..., device="auto")` | `auto`, `cpu`, `cuda`, `mps` |

지원하지 않는 제어: 감정, 피치, 에너지, 스타일

## 9. 커스텀 보이스 파인튜닝

`Base` 모델 없이 처음부터 파인튜닝하는 방식입니다.

### 데이터 준비

오디오는 **44100 Hz WAV**가 필요합니다.

```text
data/audio_001.wav|내_화자명|KR|안녕하세요.
data/audio_002.wav|내_화자명|KR|오늘 날씨가 좋네요.
```

### 학습 실행

공식 학습 스크립트와 설정은 저장소의 `docs/training.md`를 따릅니다.
