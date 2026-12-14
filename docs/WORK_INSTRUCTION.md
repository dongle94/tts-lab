# 작업 지침

이 문서는 TTS 비교 작업의 보관용 지침입니다.
현재 프로젝트는 주요 평가가 끝난 상태이므로, 새 실험을 다시 돌릴 때 필요한 원칙만 남깁니다.

## 계속 유효한 원칙

- 모델마다 별도의 `uv` 환경을 유지합니다.
- MeloTTS와 Supertonic2는 CPU 우선 모델로 취급합니다.
- Qwen3-TTS는 GPU 전용 경로로 취급합니다.
- 벤치마크 결과는 `results/` 아래에 저장하고, 모델 기준으로 비교합니다.

## 모델 문서

- [`docs/research/melotts.md`](research/melotts.md)
- [`docs/research/supertonic2.md`](research/supertonic2.md)
- [`docs/research/qwen3-tts.md`](research/qwen3-tts.md)

## 지속적으로 주의할 점

- MeloTTS의 청킹 출력은 한 번 더 깔끔하게 확인해야 합니다.
- Qwen3-TTS의 영어/혼합 언어 결과는 벤치마크 언어 전달을 검증한 뒤 다시 써야 합니다.
- Qwen3-TTS의 스트리밍은 설치된 래퍼 API 제약을 받습니다.
