# Qwen3-TTS 연구 문서

> **작성일**: 2026-03-28
> **목적**: Qwen3-TTS 모델 이해 및 커스텀 TTS 활용

## 1. 개요

**Qwen3-TTS**는 Alibaba Qwen 팀이 2026년 1월 22일 공개한 오픈소스 다국어 TTS 모델 시리즈입니다.
라이선스는 **Apache 2.0**이며 상업적 이용이 가능합니다.

### 핵심 특징

- 3초 음성으로 **제로샷 보이스 클로닝**
- 자연어 지시문으로 **감정/속도/음색 제어**
- 9개 **프리셋 스피커** 제공
- **10개 언어** 지원
- 스트리밍 생성 지원
- 10분 이상 장문 합성 가능

## 2. 아키텍처

### 이중 토크나이저 설계

| 토크나이저 | 주파수 | 특징 |
|---|---|---|
| Qwen-TTS-Tokenizer-12Hz | 12.5 Hz, 16-layer multi-codebook | 현재 공개 모델에 사용 |
| Qwen-TTS-Tokenizer-25Hz | 단일 코드북, 시맨틱 중심 | 논문에만 언급 |

### 3단계 사전학습

1. 대규모 다국어 음성 일반 학습
2. 고품질 데이터 정제
3. 컨텍스트 확장

### 사후학습

- DPO
- 스피커 파인튜닝

## 3. 모델 라인업

| 모델 | 크기 | 용도 |
|---|---|---|
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | 1.7B | 프리셋 스피커 + 자연어 스타일 지시 |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 1.7B | 자연어로 새 목소리 디자인 |
| `Qwen3-TTS-12Hz-1.7B-Base` | 1.7B | 보이스 클로닝 + 파인튜닝 베이스 |
| `Qwen3-TTS-12Hz-0.6B-CustomVoice` | 0.6B | 경량 프리셋 스피커 |
| `Qwen3-TTS-12Hz-0.6B-Base` | 0.6B | 경량 보이스 클로닝 베이스 |
| `Qwen3-TTS-Tokenizer-12Hz` | - | 독립 오디오 인코더/디코더 |

## 4. 프리셋 스피커

| 이름 | 특징 | 언어 |
|---|---|---|
| Vivian | 밝고 날카로운 젊은 여성 | 중국어 |
| Serena | 따뜻하고 부드러운 젊은 여성 | 중국어 |
| Uncle_Fu | 낮고 묵직한 중년 남성 | 중국어 |
| Dylan | 자연스러운 베이징 남성 청년 | 중국어 |
| Eric | 약간 허스키한 쓰촨 남성 | 중국어 |
| Ryan | 리듬감 있는 역동적 남성 | 영어 |
| Aiden | 밝은 미국 남성 | 영어 |
| Ono_Anna | 경쾌하고 귀여운 일본 여성 | 일본어 |
| **Sohee** | **따뜻하고 감성적인 한국 여성** | **한국어** |

## 5. 링크 모음

| 항목 | URL |
|---|---|
| GitHub | https://github.com/QwenLM/Qwen3-TTS |
| HuggingFace 컬렉션 | https://huggingface.co/collections/Qwen/qwen3-tts |
| 기술 논문 | https://arxiv.org/abs/2601.15621 |
| 온라인 데모 | https://huggingface.co/spaces/Qwen/Qwen3-TTS |
| Voice Design 데모 | https://huggingface.co/spaces/Qwen/Qwen3-TTS-Voice-Design |
| DashScope API 문서 | https://www.alibabacloud.com/help/en/model-studio/qwen-tts |

## 6. 설치

```bash
conda create -n qwen3-tts python=3.12 -y
conda activate qwen3-tts

pip install -U qwen-tts soundfile
pip install -U flash-attn --no-build-isolation
```

## 7. 사용법

주요 사용 패턴은 다음 세 가지입니다.

| 모드 | 모델 | 설명 |
|---|---|---|
| A. 프리셋 스피커 | `1.7B-CustomVoice` | 내장 목소리를 선택해 사용 |
| B. 지시문 스타일 제어 | `1.7B-CustomVoice` | `instruct` 파라미터로 감정/속도/톤 제어 |
| C. 3초 목소리 클로닝 | `1.7B-Base` | 레퍼런스 오디오로 목소리 복제 |

### 자연어 지시 작성 팁

- 추상어보다 구체적인 묘사가 좋습니다.
- 감정, 속도, 피치를 같이 지정할 수 있습니다.
- 한국어 지시문도 잘 작동합니다.

## 8. 모드별 예시

예시 코드는 원문 API 이름을 유지한 채 그대로 사용할 수 있습니다.

## 9. 요약

Qwen3-TTS는 자연성, 클로닝, 지시 반영이 강한 모델이며, GPU 환경에서 쓰는 것이 전제입니다.
