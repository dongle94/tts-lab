# tts-lab

`tts-lab`은 세 개의 TTS 모델 `MeloTTS`, `Supertonic2`, `Qwen3-TTS`를 비교·검증하기 위한 연구 작업공간입니다.

이 저장소의 목적은 제품을 만드는 것이 아니라, 각 모델의 실제 강점, 한계, 운영 비용을 정리하는 데 있습니다.

## 저장소 구성

- `docs/research/`: 모델별 연구 노트와 사용 참고 문서
- `scripts/`: 벤치마크 실행기와 모델 실행 보조 스크립트
- `results/`: phase별 결과, 요약, 오디오 샘플, 비교 보고서

## 먼저 읽을 문서

1. [`results/README.md`](results/README.md)에서 결과를 모델 기준으로 훑어봅니다.
2. 필요한 모델의 문서를 [`docs/research/`](docs/research/)에서 읽습니다.
3. [`docs/SUMMARY.md`](docs/SUMMARY.md)에서 현재 프로젝트 상태를 확인합니다.
4. 문서 작성 기준은 [`docs/STYLE_GUIDE.md`](docs/STYLE_GUIDE.md)를 따릅니다.

## 현재 상태

| 모델 | 핵심 포인트 | 주요 산출물 |
|---|---|---|
| MeloTTS | CPU 기준선, 속도 제어, 액센트 지원 | Phase 2 벤치마크와 청취 평가 |
| Supertonic2 | 빠른 로컬 TTS 기준선, style/step 탐색 | Phase 1 벤치마크와 청취 평가 |
| Qwen3-TTS | 자연어 지시, 보이스 클로닝, 보이스 디자인 | Phase 3 벤치마크, 모드 테스트, 오디오 샘플 |

## 유용한 파일

- [`scripts/benchmark_tts.py`](scripts/benchmark_tts.py): 공통 벤치마크 러너
- [`scripts/qwen_phase3.py`](scripts/qwen_phase3.py): Qwen3-TTS 전용 모드 점검
- [`docs/SUMMARY.md`](docs/SUMMARY.md): 간단한 프로젝트 상태 요약
- [`docs/WORK_INSTRUCTION.md`](docs/WORK_INSTRUCTION.md): 보관용 작업 지침
- [`docs/STYLE_GUIDE.md`](docs/STYLE_GUIDE.md): 문서 작성 언어와 서술 규칙

## 최소 실행 예시

```bash
# Supertonic2 벤치마크
python scripts/benchmark_tts.py --phase phase1 --model supertonic2

# MeloTTS 벤치마크
python scripts/benchmark_tts.py --phase phase2 --model melotts

# Qwen3-TTS Phase 3 점검
python scripts/qwen_phase3.py
```

## 문서 원칙

이 저장소의 문서는 기본적으로 한국어로 작성합니다.
모델명, API 이름, 파일 경로, 명령어, 옵션명처럼 원문 표기가 필요한 항목만 영어를 유지합니다.
