# Repository Guidelines

## Project Structure & Module Organization

This repository is a TTS research workspace, not an application codebase.

- `scripts/`: benchmark runners and model-specific helpers
- `docs/`: project summary, workflow notes, and model research docs
- `docs/research/`: detailed notes for `MeloTTS`, `Supertonic2`, and `Qwen3-TTS`
- `results/`: phase-based outputs, reports, and audio samples

Keep new artifacts close to their model and phase. For example, place Qwen3-TTS outputs under `results/phase3/qwen3-tts/`.

## Build, Test, and Development Commands

There is no build system here. Use the benchmark scripts directly:

- `python scripts/benchmark_tts.py --phase phase1 --model supertonic2`: run the Supertonic2 benchmark
- `python scripts/benchmark_tts.py --phase phase2 --model melotts`: run the MeloTTS benchmark
- `python scripts/qwen_phase3.py`: run the Qwen3-TTS mode checks

Use the model-specific `uv` environments under `envs/` when they exist; do not mix packages across models.

## Coding Style & Naming Conventions

Use ASCII unless the existing file is already localized. Prefer concise, explicit names.

- Python: 4-space indentation, standard library first, type hints when helpful
- File names: lowercase with underscores for scripts; model outputs should include model and phase context
- Research docs: keep the default language Korean, while preserving model names, API names, commands, and paths in English

When editing benchmark code, keep model adapters and case definitions easy to scan. Avoid large implicit behavior changes.

## Testing Guidelines

This project validates changes by re-running the relevant benchmark or helper script and checking the generated JSON, Markdown, and WAV outputs.

- Prefer targeted reruns over full-suite execution
- Verify that outputs are written to the expected `results/{phase}/{model}/` directory
- If you touch `scripts/benchmark_tts.py`, confirm the affected phase still writes valid `benchmark.json`

## Commit & Pull Request Guidelines

Recent commits use a simple conventional format such as `feat(phase3): ...`, `fix: ...`, and `docs: ...`.

Pull requests should include:

- a short summary of the change
- the commands used to verify it
- links to updated result files or reports when applicable
- screenshots only if the change affects rendered documentation

## Agent-Specific Instructions

Do not rewrite unrelated phase results. If a change affects model behavior or benchmark numbers, note the impact explicitly in the relevant docs under `docs/` or `results/`.
