# Supertonic2 연구 문서

> **작성일**: 2026-03-28
> **출처**: arXiv `2503.23108`, GitHub `supertone-inc/supertonic`, HuggingFace `Supertone/supertonic-2`

## 1. 개요

Supertonic2는 Supertone Inc.가 개발한 **온디바이스 다국어 TTS 시스템**입니다.
66M 파라미터 규모이며 ONNX Runtime으로 로컬에서 실행됩니다.
논문명은 *SupertonicTTS: Towards Highly Efficient and Streamlined Text-to-Speech System*입니다.

### 버전 히스토리

| 버전 | 출시 | 파라미터 | 언어 |
|---|---|---|---|
| Supertonic 1 | 2025-11 | 44M | 영어 전용 |
| Supertonic 2 | 2026-01-06 | 66M | EN / KO / ES / PT / FR |

## 2. 아키텍처

**Flow-matching 기반** 모델입니다.

### 2.1 Speech Autoencoder

- **Encoder**: Vocos 기반 ConvNeXt 블록
- **Decoder**: dilated ConvNeXt 블록
- **학습**: reconstruction, adversarial, feature-matching loss 사용

### 2.2 Text-to-Latent 모듈

- **알고리즘**: Flow-matching
- **Reference Encoder**: 음색 스타일 처리
- **Text Encoder**: 문자 단위 입력
- **G2P 모듈 불필요**

### 2.3 Duration Predictor

- 텍스트와 레퍼런스 임베딩으로 발화 길이를 예측합니다.

### 2.4 ONNX 배포 파이프라인

```text
Duration Predictor → Text Encoder → Vector Estimator → Vocoder
```

### 2.5 핵심 포인트

1. 저차원 잠재 공간으로 연산량을 줄였습니다.
2. ConvNeXt 중심 설계로 추론이 빠릅니다.
3. 문자 레벨 입력이라 G2P가 필요 없습니다.
4. Context-sharing batch expansion으로 메모리 효율을 높였습니다.

## 3. 학습 데이터

| 컴포넌트 | 데이터셋 | 규모 |
|---|---|---|
| Speech Autoencoder | 공개 + 내부 데이터 | 11,167시간, 약 14,000 화자 |
| TTL + Duration Predictor | LJSpeech, VCTK, Hi-Fi TTS, LibriTTS | 945시간, 2,576 화자 |

샘플레이트는 연구용 44.1 kHz, 배포 ONNX는 24 kHz입니다.

## 4. 성능 벤치마크

### 4.1 추론 속도

| 하드웨어 | 단문 | 중문 | 장문 | RTF |
|---|---|---|---|---|
| M4 Pro CPU | 912 | 1,048 | 1,263 | 0.012–0.015 |
| M4 Pro WebGPU | 996 | 1,801 | 2,509 | 0.006–0.014 |
| RTX 4090 | 2,615 | 6,548 | 12,164 | 0.001–0.005 |

### 4.2 품질

Supertonic 계열은 작은 파라미터 대비 품질이 좋고, WER/CER 지표도 강한 편입니다.

## 5. 설치 및 환경

### 5.1 저장소 정보

- GitHub: https://github.com/supertone-inc/supertonic
- HuggingFace: https://huggingface.co/Supertone/supertonic-2
- PyPI: https://pypi.org/project/supertonic/
- Python API 문서: https://supertone-inc.github.io/supertonic-py/

### 5.2 요구 사항

- Python 3.9–3.12
- `onnxruntime==1.23.1`
- GPU는 필요하지 않습니다.

### 5.3 설치 방법

Python API를 쓸 때는 PyPI 설치가 가장 간단하고, 저장소 예제를 직접 돌릴 때는 클론 방식이 편합니다.

## 6. 사용법

### 6.1 Python API

```python
from supertonic import TTS

tts = TTS(auto_download=True)
style = tts.get_voice_style(voice_name="F2")
wav, duration = tts.synthesize("안녕하세요, 수퍼토닉입니다.", voice_style=style, lang="ko")
tts.save_audio(wav, "output.wav")
```

### 6.2 CLI

```bash
uv run example_onnx.py --voice-style ../assets/F2.json --text "Hello, this is Supertonic." --lang en --total-step 5 --speed 1.05 --save-dir results
```

### 6.3 추론 흐름

```text
Raw text → UnicodeProcessor → Duration Predictor → Text Encoder → Vector Estimator → Vocoder → WAV
```

## 7. 지원 언어 및 스타일

| 언어 | 코드 |
|---|---|
| 영어 | `en` |
| 한국어 | `ko` |
| 스페인어 | `es` |
| 포르투갈어 | `pt` |
| 프랑스어 | `fr` |

## 8. 요약

Supertonic2는 로컬 CPU TTS 기준선으로 적합하며, 속도와 안정성이 강점입니다.
