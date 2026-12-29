# LLM-Based Short-Term PV Power Forecasting

Literature notes and experiment scaffold for LLM-based short-term
photovoltaic (PV) power forecasting on PVOD v5.

## Contents and current status

- **Stage**: literature deep/skim reading completed and `research_plan_cn.md`
  is the single authoritative blueprint. The initial `run_exp.py` / `src/`
  scaffold was written earlier and is **paused pending alignment** with the
  blueprint (Qwen3.5-4B, routes A/B/C, two-cutpoint `split` ratios, deep-learning
  baselines only, PVOD business protocol without extra timing design).
  **No LLM training experiments and no model weights have been downloaded.**
- **Single authoritative research plan and literature basis (Chinese)**:
  [research_plan_cn.md](research_plan_cn.md)
- **Literature index and manual PDF download URLs (Chinese)**:
  [literature/阅读笔记索引与下载清单_cn.md](literature/阅读笔记索引与下载清单_cn.md)
- **Main reference paper deep-reading note (Chinese)**:
  [literature/reading_notes/ge-2025-cov-time-llm.md](literature/reading_notes/ge-2025-cov-time-llm.md)
- **Skim reading notes (abstract/keywords only, grouped by mechanism)**:
  - [literature/reading_notes/skim-zh-pku.md](literature/reading_notes/skim-zh-pku.md)
  - [literature/reading_notes/skim-en-sci.md](literature/reading_notes/skim-en-sci.md)
  - [literature/reading_notes/skim-llm-methods.md](literature/reading_notes/skim-llm-methods.md)
- **Canonical configuration**: [config.yaml](config.yaml) (all keys explicit;
  local overrides go to git-ignored `config.local.yaml`). Unified split cutpoints
  live in `split.pos1` / `split.pos2` (default 0.7 / 0.8) and Chinese prompt
  templates in `prompt.static_text` / `prompt.dynamic_template` /
  `prompt.regime_phrases`.
- **Model weight downloader (pure stdlib, HF safetensors + configs)**:
  [fetch_model.py](fetch_model.py) (resumable `.part` + SHA-256, never
  overwrites targets, stops immediately on 401/403/404/429).
- **Initial CLI scaffold**: [run_exp.py](run_exp.py), with OOP modules in
  `src/` (no `sys.path` modifications; run from repository root).

## Environment requirements

- Baseline repository stack: Python `>=3.13,<3.14`, `numpy`, `pandas`, `torch`,
  `PyYAML` (already present in the project environment).
- `fetch_model.py` and static checks use only the Python standard library and
  do not require `transformers`.
- Route A (offline GGUF embedding extraction via llama.cpp) trains only the
  downstream PyTorch module without `transformers`. Routes B and C require
  `transformers>=5.0` (for `qwen3_5`) and HF `.safetensors` weights on the
  training machine, installed by the user in a user-managed environment.

## Usage

Query planned download files or download HF weights for `Qwen/Qwen3.5-4B`:

```bash
python -X utf8 projects/llm_power_forecast/fetch_model.py --repo Qwen/Qwen3.5-4B --list-only
python -X utf8 projects/llm_power_forecast/fetch_model.py --repo Qwen/Qwen3.5-4B --out-dir D:/models/Qwen3.5-4B
```

Inspect the initial scaffold configuration statically (formal runs are paused
until user authorization and alignment with `research_plan_cn.md`):

```bash
python -X utf8 projects/llm_power_forecast/run_exp.py --list
python -X utf8 projects/llm_power_forecast/run_exp.py --check-plan
```

## License

MIT (same license as the `renewable-power-forecasting` repository). Raw data,
third-party PDFs, extracted full text and model weights stay local and are
Git-ignored.

## Author

- **Author**: yinlb (yinlb3@foxmail.com)

Last Updated: 2026-12-29
