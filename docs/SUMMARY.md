# 요약

이 저장소는 세 모델에 대한 주요 평가 흐름을 이미 한 차례 마친 상태입니다.
이제 남은 가치는 보고서를 읽고, 필요한 구간만 재실행하고, 모델별 결과를 비교하는 데 있습니다.

## 완료된 Phase

- Phase 0: 공통 벤치마크 하네스와 공유 테스트 케이스
- Phase 1: Supertonic2 CPU 기준선
- Phase 2: MeloTTS CPU 기준선
- Phase 3: Qwen3-TTS GPU 평가
- Phase 4: 교차 비교와 최종 보고서 작성

## 핵심 결과

- Supertonic2: 가장 빠른 로컬 모델이며 CPU 기준선으로 적합
- MeloTTS: 액센트 지원 범위가 넓고 CPU 사용이 단순함
- Qwen3-TTS: 자연성, 지시 반영, 클로닝/디자인 기능이 가장 강함

## 알려진 주의사항

- MeloTTS의 청킹 출력은 리샘플링 관련 수치를 다시 확인할 필요가 있습니다.
- Qwen3-TTS 벤치마크는 영어/혼합 언어 케이스의 언어 처리 검증이 필요합니다.
- Qwen3-TTS의 스트리밍은 실제 packet callback API로 측정하지 못했습니다.

## 다음에 읽을 문서

- [`results/README.md`](../results/README.md): 결과를 모델 기준으로 보는 색인
- [`docs/research/melotts.md`](research/melotts.md)
- [`docs/research/supertonic2.md`](research/supertonic2.md)
- [`docs/research/qwen3-tts.md`](research/qwen3-tts.md)
