# Round 02 - review and fixes

## Issues found and fixed

1. Dual-caliber `ours_nwp` / `ours_hist` shared one data bundle built from
   the top-level config, so history features were not toggled per arm.
   Fixed by `DataBundle.rebuild` and per-arm bundle selection in runner.
   Verified: x_dim 18 -> 26 with 4 history days; trainable params
   9,089 vs 10,625.
2. `ArtifactReuse.save` stored only compact columns, which broke metric
   merging on reuse. Fixed to persist all prediction columns; reuse run
   took 0.28 s and reproduced identical metrics.
3. `random_init_backbone` combined with `quant_bits` left body on CPU and
   skipped BF16 cast. Fixed: random init builds BF16 body and is not
   marked as fixed-device.
4. `no_llm` extra Transformer ignored `model.no_llm_layers`; now uses it.
5. `extract.hf_dtype` was ignored in `hf_local`; now applied.
6. Implemented previously failed steps: artifact reuse and runtime
   estimator (`src/artifacts.py`, `src/estimator.py`).

## Verification

- Static: py_compile PASS, lint 0 issues, check-plan PASS.
- `run_demo.py`: 10/10 groups PASS; `run_exp.py --demo`: exp1-4 PASS.
- Real weights: 0.8B route A extraction 3 prompts 32.6 s (dim=1024);
  0.8B route C LoRA path load 21.5 s, first step 441.8 s (kernel
  compile), steady step 0.6 s, peak VRAM 1.99 GB.

## Status: fixed issues present in this round; not a clean round.
