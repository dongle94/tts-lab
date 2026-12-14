# 결과 색인

이 디렉터리는 모델 기준으로 보는 편이 가장 읽기 쉽습니다.
경로에는 여전히 phase 번호가 남아 있지만, 아래 표를 먼저 보는 것을 권장합니다.

## 모델별 보기

| 모델 | 주요 파일 | 내용 |
|---|---|---|
| MeloTTS | [`phase2/melotts/benchmark.json`](phase2/melotts/benchmark.json), [`phase2/melotts/mos_eval.md`](phase2/melotts/mos_eval.md) | CPU 벤치마크, 액센트 지원, 속도 테스트, 청취 노트 |
| Supertonic2 | [`phase1/supertonic2/benchmark.json`](phase1/supertonic2/benchmark.json), [`phase1/supertonic2/mos_eval.md`](phase1/supertonic2/mos_eval.md) | CPU 기준선, 스타일 스윕, step 비교, 청취 노트 |
| Qwen3-TTS | [`phase3/qwen3-tts/benchmark.json`](phase3/qwen3-tts/benchmark.json), [`phase3/qwen3-tts/phase3_modes.json`](phase3/qwen3-tts/phase3_modes.json), [`phase3/qwen3-tts/mos_eval.md`](phase3/qwen3-tts/mos_eval.md) | GPU 벤치마크, 보이스 클로닝, CustomVoice, VoiceDesign, 청취 노트 |

## 교차 비교 보고서

- [`phase4/technical_comparison.md`](phase4/technical_comparison.md)
- [`phase4/final_report.md`](phase4/final_report.md)

## 참고 파일

- [`phase0/test_scripts.md`](phase0/test_scripts.md)
- [`phase0/mos_eval_template.md`](phase0/mos_eval_template.md)
- [`phase3/instruct_cases.md`](phase3/instruct_cases.md)
