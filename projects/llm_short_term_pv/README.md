# LLM-Based Short-Term PV Power Forecasting

Experiment-ready codebase for Qwen3.5 LLM-based (LLM+NWP paradigm; model
size configurable via `model.model_name_or_path`, current target model
`Qwen3.5-4B`; 2B and 0.8B selectable via config) short-term PV power
forecasting on PVOD v5 (with 7-day per-run inference capability and
train-window strategy switches). Non-deep-learning models are excluded from
comparisons.

## Experiment definitions

- **Experiment 1: Deep-Baseline Comparison** against deep forecasting baselines.
- **Experiment 2: Ablation and LLM-Contribution Analysis** on model components
  (including `shuffled_prompt` and parameter-matched `no_llm`).
- **Experiment 3: Route A/B/C Accuracy-Efficiency Trade-off**, including
  random-feature (`random_features_a`) and random-initialization backbone
  controls.
- **Experiment 4: NWP-Condition Stratified Evaluation** (zero extra training).

## Authoritative plan and contents

- **Single authoritative Chinese blueprint and literature basis**:
  [research_plan_cn.md](research_plan_cn.md)
- **Literature index and reading notes (Chinese)**:
  [literature/阅读笔记索引与下载清单_cn.md](literature/阅读笔记索引与下载清单_cn.md)
- **Canonical explicit configuration**: [config.yaml](config.yaml)
  - Two-cutpoint chronological split: `split.pos1` / `split.pos2` (default 0.7 / 0.8).
  - Chinese prompt templates (100% config-driven): `prompt.static_text`,
    `prompt.dynamic_template`, `prompt.regime_phrases`, `prompt.site_context_template`.
  - Open pluggable design: `model.num_encoder_type` (`patch_attn`,
    `cross_var_attn`, `gdn_ssm`) and `model.llm_mode` (`cache` = route A,
    offline feature caching; `hf_frozen` = route B, frozen-backbone
    adaptation; `hf_lora` = route C, LoRA fine-tuning; `none` = NoLLM
    ablation).
- **Scripts at project root**:
  - [run_exp.py](run_exp.py): unified experiment CLI (`--list`, `--check-plan`,
    `--demo`, `--exp`, `--run-dir` with refuse-overwrite protection).
  - [extract_feat.py](extract_feat.py): pure-stdlib offline LLM prompt feature
    extractor for route A (`--from-pvod`, `--limit`, `--resume-from` into a new
    `--out`, `--mock` for offline tests; stops immediately on 401/403/404/429).
  - [run_demo.py](run_demo.py): local verification suite (10 test groups:
    style/AST lint, config validation, `core` backward-compatibility and fused
    metrics, prompts/sites, real PVOD slice windows and metrics, LoRA and
    zero-init gate gradients, extractor CLI + cache lookup, external per-run
    NWP branch, all-experiment runner demo, optional tiny real Qwen3.5 test).
    Use `--lint-only` to run static checks without creating any files.
  - [fetch_model.py](fetch_model.py): Hugging Face weight/config downloader
    using native `curl.exe` (`--progress-bar -L -C -` live bar, `.part` resume,
    stall-speed abort) plus stdlib metadata and hash checks. Uses official
    `https://huggingface.co` by default; `--endpoint` accepts preset names
    (`hf`, `hf-mirror`, `modelscope`) or URLs and selects protocol per host.
    Downloads `.safetensors` and config/tokenizer files only by default (no
    GGUF); `--gguf-only` downloads only `.gguf`, while `--include-gguf`,
    `--pattern` and `--exclude` filter weights. Pre-download HTTP HEAD checks
    skip verified-complete files, resume partial `.part` files and rename
    full-size `.part` after hash check; failed checks leave existing files
    untouched (never overwrites or deletes). Stops immediately on HTTP
    401/403/429; `--preset-qwen35-4b` uses a fixed 11-file list with no API
    listing call.
  - [gguf_meta.py](gguf_meta.py): read-only GGUF header inspector (reads only
    the first 32 MiB header block to check layers, KV heads and context length).
  - Reusable OOP modules in `src/` (`config`, `utils`, `site`, `datasets`,
    `sampling`, `bundle`, `preprocess`, `prompting`, `encoders`, `lora`,
    `backbones`, `models`, `baselines_nn`, `registry`, `trainer`,
    `metrics_eval`, `experiments`, `runner`, `artifacts`, `estimator`,
    `demo_data`). `artifacts.ArtifactReuse` validates and reuses persisted
    per-run predictions; `estimator.RunTimeEstimator` extrapolates full-run
    wall-clock from feasibility-test timing rows.
  - Literature materials in `literature/`; local PDF/TXT/XLSX files stay
    local-only and Git-ignored.

## Current verification status (2026-12-30, coding rounds R1-R4)

- Static style/AST lint: 0 issues; `run_exp.py --check-plan` PASS;
  `run_demo.py` 10/10 groups PASS; `run_exp.py --demo` all 4 experiments PASS.
- Coding converged after 4 rounds (R1 initial coding, R2 review fixes,
  R3-R4 consecutive clean rounds). Details per round in
  `reports/reviews/round_0*.md`; Chinese summary in `coding_summary_cn.md`.
- Real-weight feasibility tests (smoke tests) on the 0.8B tier: route A extraction dim=1024
  (1 prompt 26 s including load); route C LoRA step steady 0.6 s, peak
  1.99 GB (first step 441.8 s due to Triton kernel compilation).
- Formal full training has NOT been launched (waits for user approval).
- Output layout (all under `reports/`, local and Git-ignored):
  `runs/<run_id>/` experiment tables; `smoke/<round_id>/` feasibility-test artifacts;
  `estimates/` runtime extrapolations; `reviews/round_XX.md` round notes;
  `cache/` route A feature caches. Results are never overwritten.

## Usage

Static checks and offline demo (zero new packages required):

```bash
python -X utf8 projects/llm_short_term_pv/run_demo.py --lint-only
python -X utf8 projects/llm_short_term_pv/run_demo.py
python -X utf8 projects/llm_short_term_pv/run_exp.py --check-plan
python -X utf8 projects/llm_short_term_pv/run_exp.py --demo
```

Real tiny Qwen3.5 interface check after user installs `transformers` on `ml`:

```bash
# User runs installation manually (agent never installs packages):
pip install "transformers>=5.0" accelerate
python -X utf8 projects/llm_short_term_pv/run_demo.py --real-hf
```

Preparing Route A features with a local HF model (GGUF/llama.cpp HTTP
interface is kept compatible but is not used on this machine):

```bash
# config.local.yaml: extract.backend=hf_local and extract.hf_model_path
python -X utf8 projects/llm_short_term_pv/extract_feat.py --from-pvod \
    --limit 5 --out projects/llm_short_term_pv/reports/smoke/smoke5.npz
```

Legacy llama.cpp server variant (still supported):

```bash
# Optional: feasibility check on 5 unique prompts first (new file):
python -X utf8 projects/llm_short_term_pv/extract_feat.py --from-pvod \
    --limit 5 --out temp/route_a_smoke5.npz

# Full prompt embedding extraction to a new cache file:
python -X utf8 projects/llm_short_term_pv/extract_feat.py --from-pvod \
    --out temp/qwen35_prompt_cache.npz

# Point model.cache_npz_path in config.local.yaml to that cache file and run:
# model.llm_mode='cache' for route A, 'hf_frozen' for route B, 'hf_lora' for C.
python -X utf8 projects/llm_short_term_pv/run_exp.py --exp 1,4 --run-dir projects/llm_short_term_pv/reports/runs/exp1
```

Downloading HF safetensors weights for routes B/C on a user machine:

```bash
# Official endpoint by default; add --mirror hf-mirror for the mirror
python -X utf8 projects/llm_short_term_pv/fetch_model.py --repo Qwen/Qwen3.5-4B \
    --out-dir D:/models/Qwen3.5-4B --max-retries 10

# Separate GGUF download (only .gguf, filtered by quantization tag):
python -X utf8 projects/llm_short_term_pv/fetch_model.py --repo <gguf_repo> \
    --mirror hf-mirror --gguf-only --pattern "*Q4_K_M*" \
    --out-dir D:/models/qwen-gguf
```

## Environment notes

- Local baseline (`ml`): Python 3.13, `torch` (GPU-enabled), `numpy`, `pandas`,
  `pyarrow`, `PyYAML`, `scipy`, `tqdm` (already present; `core/progress_bar.py`
  provides fine-grained progress bars).
- Routes B/C with real HF weights require `transformers>=5.0` (user-installed)
  and HF `.safetensors` weights (not `.gguf`). Route C uses native PyTorch LoRA
  (`src/lora.py`); `peft` is never required. Optional `bitsandbytes` enables
  int8/4-bit weight quantization (`model.quant_bits`); BF16 with gradient
  checkpointing is the fallback. Route C never feeds predicted power back as
  input (`strategy.autoregressive_power_feedback` is hard-locked to `false`).
- Outputs are written only to new directories (never overwriting existing
  run directories or cache files).

## License

MIT (same as the `renewable-power-forecasting` repository).

## Author

- **Author**: yinlb (yinlb3@foxmail.com)

Last Updated: 2026-12-29
