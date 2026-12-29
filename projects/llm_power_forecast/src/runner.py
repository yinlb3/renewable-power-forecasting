# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Experiment orchestration runner for the unified entry script."""

import copy
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.config import apply_overrides, save_json
from src.datasets import (
    DataSourceAdapter,
    EliaOpenMeteoAdapter,
    LocalCsvAdapter,
    PowerWeatherFrame,
)
from src.experiments import EXPERIMENT_REGISTRY, ArmSpec, Experiment
from src.metrics_eval import ForecastEvaluator
from src.priors import PhysicalPrior
from src.preprocess import FeatureScaler
from src.registry import build_model, build_prior, build_scenario_profiler
from src.sampling import ProtocolSplitter, WindowBank
from src.trainer import BankBatchLoader, ForecastTrainer
from src.utils import resolve_device, set_global_seed


class _ArmPrepared:
    """
    Internal bundle of fitted preprocessing and split positions for one arm.

    Attributes:
        src_bank: Source-domain WindowBank.
        eval_bank: WindowBank on which final test metrics are computed.
        scaler: Fitted feature scaler.
        prior: Fitted physical prior.
        train_pos: Source training positions for main fit.
        val_pos: Source validation positions for early stopping and val score.
        test_pos: Final test positions in eval_bank.
        base_test_pos: Source-domain test positions for cross-domain Eq.24.
        fs_pos: Target few-shot adaptation positions (empty if not few-shot).
    """

    def __init__(self, src_bank: WindowBank, eval_bank: WindowBank,
                 scaler: FeatureScaler, prior: PhysicalPrior,
                 train_pos: np.ndarray, val_pos: np.ndarray,
                 test_pos: np.ndarray, base_test_pos: np.ndarray,
                 fs_pos: np.ndarray) -> None:
        self.src_bank = src_bank
        self.eval_bank = eval_bank
        self.scaler = scaler
        self.prior = prior
        self.train_pos = train_pos
        self.val_pos = val_pos
        self.test_pos = test_pos
        self.base_test_pos = base_test_pos
        self.fs_pos = fs_pos

    def copy(self) -> '_ArmPrepared':
        """Return a deep copy of prepared arm data."""
        return copy.deepcopy(self)


class ExperimentRunner:
    """
    Executes requested experiments sequentially into brand-new directories.

    Uses one fixed reference ScenarioProfiler for test weather-regime labels
    across all arms so stratified comparisons are apples-to-apples.

    Attributes:
        _base_cfg: Validated base configuration dictionary.
        _project_dir: Subproject root Path.
        _frame_cache: Cache of loaded PowerWeatherFrame instances by key.
        _bank_cache: Cache of WindowBank instances by geometry and frame key.
    """

    def __init__(self, cfg: dict, project_dir: Path) -> None:
        """
        Initialize runner with base configuration.

        Args:
            cfg (dict): Validated base config dictionary.
            project_dir (Path): Subproject root directory Path.
        """
        self._base_cfg = copy.deepcopy(cfg)
        self._project_dir = Path(project_dir)
        self._frame_cache: dict[tuple, PowerWeatherFrame] = {}
        self._bank_cache: dict[tuple, WindowBank] = {}

    def _frame_cache_key(self, cfg_arm: dict, is_target: bool) -> tuple:
        """Build cache key for raw input frames."""
        d = cfg_arm['data']
        p = cfg_arm['paths']
        loc = d['local_csv']
        csv_p = (
            str(p['target_local_csv_path'])
            if is_target and not loc['region_col']
            else str(p['local_csv_path'])
        )
        return (
            d['adapter_kind'], str(d['weather_source']),
            d['target_region'] if is_target else d['source_region'], csv_p,
        )

    def _local_csv_path(self, cfg_arm: dict, is_target: bool) -> Path:
        """Resolve local CSV path for source or target adapter."""
        p_cfg = cfg_arm['paths']
        loc = cfg_arm['data']['local_csv']
        if is_target and not loc['region_col']:
            tgt_rel = str(p_cfg['target_local_csv_path'])
            if not tgt_rel:
                raise ValueError(
                    'Cross-region local_csv needs paths.target_local_csv_path '
                    'or data.local_csv.region_col for region filtering.'
                )
            raw = Path(tgt_rel)
        else:
            raw = Path(p_cfg['local_csv_path'])
        return raw if raw.is_absolute() else self._project_dir / raw

    def _load_frame(self, cfg_arm: dict, is_target: bool) -> PowerWeatherFrame:
        """Load and cache canonical frame for source or target region."""
        key = self._frame_cache_key(cfg_arm, is_target)
        if key in self._frame_cache:
            return self._frame_cache[key]
        d_cfg = cfg_arm['data']
        p_cfg = cfg_arm['paths']
        region = d_cfg['target_region'] if is_target else d_cfg['source_region']
        adapter: DataSourceAdapter
        if d_cfg['adapter_kind'] == 'elia_openmeteo':
            adapter = EliaOpenMeteoAdapter(
                d_cfg, p_cfg, self._project_dir, region
            )
        elif d_cfg['adapter_kind'] == 'local_csv':
            adapter = LocalCsvAdapter(
                d_cfg, region, csv_path=self._local_csv_path(cfg_arm, is_target)
            )
        else:
            raise ValueError('Unknown data.adapter_kind in config.')
        frame = adapter.load()
        self._frame_cache[key] = frame
        return frame

    def _get_bank(self, cfg_arm: dict, is_target: bool) -> WindowBank:
        """Get or construct lightweight WindowBank for config geometry."""
        fk = self._frame_cache_key(cfg_arm, is_target)
        p = cfg_arm['protocol']
        irr_idx = int(cfg_arm['data']['irradiance_cov_index'])
        bkey = (fk, p['hist_steps'], p['gap_steps'], p['target_steps'], irr_idx)
        if bkey not in self._bank_cache:
            frame = self._load_frame(cfg_arm, is_target)
            self._bank_cache[bkey] = WindowBank(
                frame, p['hist_steps'], p['target_steps'],
                p['gap_steps'], irr_idx,
            )
        return self._bank_cache[bkey]

    def _input_space(self, arm_cfg: dict) -> str:
        """Determine hist_power input scale required by model kind."""
        if arm_cfg['model']['kind'] == 'paper_time_llm':
            return str(arm_cfg['model']['paper_target_space'])
        return 'unit'

    def _make_loader(self, bank: WindowBank, pos: np.ndarray,
                     prep: _ArmPrepared, arm_cfg: dict,
                     shuffle: bool, seed: int,
                     batch_size: int | None = None) -> BankBatchLoader:
        """Build a BankBatchLoader using explicit config hyperparameters."""
        t_cfg = arm_cfg['training']
        bs = int(batch_size) if batch_size is not None else (
            int(t_cfg['batch_size']) if shuffle
            else int(t_cfg['eval_batch_size'])
        )
        return BankBatchLoader(
            bank, pos, prep.scaler, prep.prior, self._input_space(arm_cfg),
            float(arm_cfg['target']['u_max']),
            bool(arm_cfg['target']['clip_zero']),
            bs, shuffle, seed,
        )

    def _prepare_arm(self, arm_cfg: dict, arm: ArmSpec) -> _ArmPrepared:
        """Build splits and fit scalers/prior strictly on source train data."""
        src_bank = self._get_bank(arm_cfg, False)
        splitter = ProtocolSplitter(arm_cfg['protocol'])
        f_cfg = arm_cfg['features']
        scaler = FeatureScaler(
            f_cfg['scaling_mode'], f_cfg['cov_scales'],
            arm_cfg['model']['zscore_eps'],
        )
        u_max = float(arm_cfg['target']['u_max'])
        lat = float(arm_cfg['data']['source_lat'])
        lon = float(arm_cfg['data']['source_lon'])
        prior = build_prior(arm_cfg['prior'], lat, lon, u_max)
        unsafe_global = f_cfg['scaling_mode'] == 'global_zscore_unsafe'

        empty_i = np.empty(0, dtype=np.int64)
        if arm.eval_mode == 'in_domain':
            splits = splitter.make_in_domain_splits(src_bank)
            tr_p = splits['train'].positions
            va_p = splits['val'].positions
            te_p = splits['test'].positions
            src_bank.fit_scaler_and_prior(tr_p, scaler, prior)
            if unsafe_global:
                frame = self._load_frame(arm_cfg, False)
                scaler.fit(frame.power_mw, frame.cov)
            return _ArmPrepared(
                src_bank, src_bank, scaler, prior,
                tr_p, va_p, te_p, empty_i, empty_i,
            )

        tgt_bank = self._get_bank(arm_cfg, True)
        fs_days = 0
        if arm.eval_mode == 'few_shot':
            fs_days = int(arm_cfg['protocol']['few_shot_days'])
        spd = max(1, 1440 // int(arm_cfg['data']['freq_minutes']))
        ts = splitter.make_cross_region_splits(src_bank, tgt_bank, fs_days, spd)
        src_bank.fit_scaler_and_prior(ts.src_train.positions, scaler, prior)
        if unsafe_global:
            frame = self._load_frame(arm_cfg, False)
            scaler.fit(frame.power_mw, frame.cov)
        return _ArmPrepared(
            src_bank, tgt_bank, scaler, prior,
            ts.src_train.positions, ts.src_val.positions,
            ts.tgt_test.positions, ts.src_test.positions,
            ts.tgt_few_shot.positions,
        )

    def _external_arrays(self, loader: BankBatchLoader) -> tuple[dict, float]:
        """Collect official forecast baseline arrays and row coverage."""
        keys = (
            'official_mw', 'target_mw', 'cap_mw', 'prior_unit', 'fut_irr_wm2'
        )
        buckets: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        total_rows = 0
        for b in loader:
            for k in keys:
                val = getattr(b, k).numpy()
                buckets[k].append(val)
            total_rows += int(b.target_mw.shape[0])
        raw = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
        off = raw['official_mw']
        ok = np.isfinite(off).all(axis=1) & (off >= 0.0).all(axis=1)
        if not np.any(ok):
            raise ValueError('Official baseline column contains no valid rows.')
        clean = {
            'pred_mw': off[ok],
            'target_mw': raw['target_mw'][ok],
            'cap_mw': raw['cap_mw'][ok],
            'prior_unit': raw['prior_unit'][ok],
            'fut_irr_wm2': raw['fut_irr_wm2'][ok],
        }
        coverage = float(np.sum(ok)) / max(float(total_rows), 1.0)
        return clean, coverage

    def _run_single_seed(
            self, seed: int, arm_cfg: dict, arm: ArmSpec,
            prep: _ArmPrepared, seed_dir: Path, device: torch.device,
            evaluator: ForecastEvaluator) -> tuple[dict, dict[str, np.ndarray]]:
        """Train and evaluate one seed; return record and test arrays."""
        set_global_seed(seed, bool(arm_cfg['training']['deterministic']))
        model = build_model(
            arm_cfg, prep.src_bank.n_cov,
            train_p_mean=prep.scaler.p_mean, train_p_std=prep.scaler.p_std,
        )
        trainer = ForecastTrainer(model, arm_cfg['training'], device)
        train_ld = self._make_loader(
            prep.src_bank, prep.train_pos, prep, arm_cfg, True, seed
        )
        val_ld = self._make_loader(
            prep.src_bank, prep.val_pos, prep, arm_cfg, False, seed
        )
        test_ld = self._make_loader(
            prep.eval_bank, prep.test_pos, prep, arm_cfg, False, seed
        )

        fit_info = trainer.fit(train_ld, val_ld, seed_dir)
        ft_info = {}
        if arm.eval_mode == 'few_shot':
            fs_ld = self._make_loader(
                prep.eval_bank, prep.fs_pos, prep, arm_cfg, True, seed
            )
            ft_info = trainer.finetune(
                fs_ld,
                epochs=int(arm_cfg['training']['finetune_epochs']),
                lr=float(arm_cfg['training']['finetune_learning_rate']),
                trainable_substrings=list(
                    arm_cfg['training']['finetune_trainable_substrings']
                ),
            )

        val_res = trainer.predict(val_ld)
        val_m = evaluator.basic_metrics(
            val_res['target_mw'], val_res['pred_mw'],
            val_res['cap_mw'], val_res['prior_unit'],
        )
        test_res = trainer.predict(test_ld)
        test_m = evaluator.evaluate_results(test_res)
        if prep.base_test_pos.size > 0:
            base_ld = self._make_loader(
                prep.src_bank, prep.base_test_pos, prep, arm_cfg, False, seed
            )
            base_res = trainer.predict(base_ld)
            bm = evaluator.basic_metrics(
                base_res['target_mw'], base_res['pred_mw'],
                base_res['cap_mw'], base_res['prior_unit'],
            )
            de_z = evaluator.cross_domain_error_increase(
                bm['rmse_mw'], bm['capacity_ref_mw'],
                test_m['rmse_mw'], test_m['capacity_ref_mw'],
            )
            test_m['dE_rms_cap_increase_vs_source_pct'] = de_z

        seed_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            seed_dir / 'test_predictions.npz',
            pred_mw=test_res['pred_mw'], target_mw=test_res['target_mw'],
        )
        val_brief = {
            'rmse_mw': float(val_m['rmse_mw']),
            'nrmse_cap_all_day_pct': float(val_m['nrmse_cap_all_day_pct']),
        }
        rec = {
            'seed': int(seed), 'model_meta': model.metadata(),
            'fit_info': fit_info, 'finetune_info': ft_info,
            'val_metrics': val_brief, 'test_metrics': test_m,
        }
        del model, trainer
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        return rec, test_res

    def _run_arm(
            self, arm: ArmSpec, arm_cfg: dict, arm_dir: Path,
            device: torch.device,
            evaluator: ForecastEvaluator) -> tuple[dict, dict | None]:
        """Run one arm (external baseline or multi-seed model training)."""
        arm_dir.mkdir(parents=True, exist_ok=False)
        save_json(arm_dir / 'arm_config.json', arm_cfg)
        prep = self._prepare_arm(arm_cfg, arm)

        if arm.is_external_baseline:
            loader = self._make_loader(
                prep.eval_bank, prep.test_pos, prep, arm_cfg, False, 0
            )
            res, coverage = self._external_arrays(loader)
            metrics = evaluator.evaluate_results(res)
            meta = {
                'control_label': 'EXTERNAL_FIELD_BASELINE',
                'is_pretrained_llm': False,
                'model_class': 'OfficialForecastColumn',
            }
            rec_out = {
                'arm_id': arm.arm_id, 'model_kind': arm.model_kind,
                'eval_mode': arm.eval_mode, 'tags': list(arm.tags),
                'model_meta': meta, 'official_row_coverage': coverage,
                'test_metrics': metrics,
            }
            save_json(arm_dir / 'arm_metrics.json', rec_out)
            return rec_out, res

        seeds = [int(s) for s in arm_cfg['training']['seeds']]
        seed_records = []
        pred_sum = None
        ref_target = None
        ref_cap = None
        model_meta = {}
        for i_s, seed in enumerate(seeds, 1):
            print(f'  Running seed {seed} ({i_s}/{len(seeds)})...', flush=True)
            s_dir = arm_dir / f'seed_{seed}'
            rec, t_res = self._run_single_seed(
                seed, arm_cfg, arm, prep, s_dir, device, evaluator
            )
            seed_records.append(rec)
            model_meta = rec['model_meta']
            p_mw = np.asarray(t_res['pred_mw'], dtype=np.float64)
            pred_sum = p_mw.copy() if pred_sum is None else pred_sum + p_mw
            if ref_target is None:
                ref_target = np.asarray(
                    t_res['target_mw'], dtype=np.float64
                ).copy()
                ref_cap = np.asarray(t_res['cap_mw'], dtype=np.float64).copy()
            del t_res

        mean_pred = pred_sum / max(len(seeds), 1)
        mean_res = {
            'pred_mw': mean_pred, 'target_mw': ref_target, 'cap_mw': ref_cap
        }
        agg = self._aggregate_seed_metrics(seed_records)
        row = {
            'arm_id': arm.arm_id, 'model_kind': arm.model_kind,
            'eval_mode': arm.eval_mode, 'tags': list(arm.tags),
            'model_meta': model_meta, 'n_seeds': len(seeds),
            'metrics_mean_std': agg,
            'val_rmse_mw_mean': float(
                np.mean([r['val_metrics']['rmse_mw'] for r in seed_records])
            ),
            'per_seed': seed_records,
        }
        save_json(arm_dir / 'arm_metrics.json', row)
        compact = {k: v for k, v in row.items() if k != 'per_seed'}
        return compact, mean_res

    @staticmethod
    def _aggregate_seed_metrics(seed_records: list[dict]) -> dict:
        """Compute mean and std of numeric test metrics across seeds."""
        keys = (
            'rmse_mw', 'mae_mw', 'eta_all_day_pct', 'nrmse_cap_all_day_pct',
            'rmse_daytime_mw', 'nrmse_cap_daytime_pct',
            'mean_gate', 'attn_norm_entropy_mean',
            'dE_rms_cap_increase_vs_source_pct',
        )
        out = {}
        for key in keys:
            vals = [
                float(r['test_metrics'][key])
                for r in seed_records
                if key in r['test_metrics']
                and np.isfinite(r['test_metrics'][key])
            ]
            if vals:
                out[f'{key}_mean'] = float(np.mean(vals))
                out[f'{key}_std'] = float(np.std(vals))
        vals_val = [
            float(r['fit_info']['best_val_loss_unit']) for r in seed_records
        ]
        out['best_val_loss_unit_mean'] = float(np.mean(vals_val))
        return out

    def _run_experiment(
            self, exp_obj: Experiment, run_dir: Path,
            device: torch.device,
            evaluator: ForecastEvaluator) -> list[dict]:
        """Execute all arms of one experiment and compute paired comparisons."""
        exp_dir = run_dir / f'exp{exp_obj.EXP_ID}'
        exp_dir.mkdir(parents=True, exist_ok=False)
        arms = exp_obj.build_arms(self._base_cfg)
        resolved = [apply_overrides(self._base_cfg, a.overrides) for a in arms]

        rows = []
        mean_map: dict[str, dict] = {}
        n_arms = len(arms)
        for idx, (arm, arm_cfg) in enumerate(zip(arms, resolved), 1):
            print(
                f'[Exp {exp_obj.EXP_ID} Arm {idx}/{n_arms}] {arm.arm_id} '
                f'(mode={arm.eval_mode}, external={arm.is_external_baseline})',
                flush=True,
            )
            arm_dir = exp_dir / arm.arm_id
            compact, mean_res = self._run_arm(
                arm, arm_cfg, arm_dir, device, evaluator
            )
            compact['experiment_id'] = exp_obj.EXP_ID
            rows.append(compact)
            if mean_res is not None:
                mean_map[arm.arm_id] = mean_res

        ref_id = exp_obj.REFERENCE_ARM_ID
        for row in rows:
            aid = row['arm_id']
            if aid in mean_map and ref_id in mean_map and aid != ref_id:
                row['paired_vs_reference'] = evaluator.compare_two_models(
                    mean_map[aid], mean_map[ref_id]
                )

        candidates = [
            r for r in rows
            if 'val_rmse_mw_mean' in r
            and 'LEAKAGE_RISK_DIAGNOSTIC' not in r['tags']
        ]
        best_val = None
        if candidates:
            chosen = min(candidates, key=lambda r: r['val_rmse_mw_mean'])
            best_val = {
                'arm_id': chosen['arm_id'],
                'selection_criterion': 'minimum mean validation RMSE (MW)',
                'val_rmse_mw': chosen['val_rmse_mw_mean'],
                'test_rmse_mw_mean': chosen['metrics_mean_std']['rmse_mw_mean'],
            }

        exp_summary = exp_obj.describe()
        exp_summary['best_validation_selection'] = best_val
        exp_summary['arms'] = rows
        save_json(exp_dir / 'experiment_summary.json', exp_summary)
        return rows

    def run_experiments(self, exp_ids: list[str],
                        run_dir: Path | None) -> Path:
        """
        Run requested experiments into a new non-existing run directory.

        Args:
            exp_ids (list[str]): Canonical experiment ids ('1'..'6').
            run_dir (Path | None): Output directory; must not already exist.

        Returns:
            Path: Path to written master summary.json.
        """
        if run_dir is None:
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            run_dir = (
                self._project_dir / self._base_cfg['paths']['output_root']
                / f'run_{stamp}'
            )
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / 'config_snapshot.json', self._base_cfg)

        device = resolve_device(self._base_cfg['training']['device'])
        # Fixed regime profiler ensures identical weather-regime partitions.
        evaluator = ForecastEvaluator(
            self._base_cfg['metrics'],
            build_scenario_profiler(self._base_cfg['prompt']),
        )

        all_rows = []
        for eid in exp_ids:
            exp_obj = EXPERIMENT_REGISTRY[eid]()
            all_rows.extend(
                self._run_experiment(exp_obj, run_dir, device, evaluator)
            )

        save_json(run_dir / 'summary.json', {'arms': all_rows})
        self._write_summary_csv(run_dir / 'summary.csv', all_rows)
        self._write_summary_md(run_dir / 'summary.md', all_rows)
        return run_dir / 'summary.json'

    @staticmethod
    def _write_summary_csv(path: Path, rows: list[dict]) -> None:
        """Write flat CSV summary of main metrics per arm."""
        cols = [
            'experiment_id', 'arm_id', 'model_kind', 'eval_mode',
            'control_label',
            'tags', 'rmse_mw_mean', 'nrmse_cap_all_day_pct_mean',
            'eta_all_day_pct_mean', 'val_rmse_mw_mean',
            'paired_err_reduction_pct_vs_ref', 'paired_dm_p_vs_ref',
        ]
        with path.open('w', encoding='utf-8', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            for r in rows:
                ms = r.get('metrics_mean_std', {})
                pv = r.get('paired_vs_reference', {})
                tags = '|'.join(r['tags'])
                writer.writerow({
                    'experiment_id': r['experiment_id'],
                    'arm_id': r['arm_id'],
                    'model_kind': r['model_kind'],
                    'eval_mode': r['eval_mode'],
                    'control_label': r.get('model_meta', {}).get(
                        'control_label', 'UNKNOWN'
                    ),
                    'tags': tags,
                    'rmse_mw_mean': ms.get('rmse_mw_mean', ''),
                    'nrmse_cap_all_day_pct_mean': ms.get(
                        'nrmse_cap_all_day_pct_mean', ''
                    ),
                    'eta_all_day_pct_mean': ms.get('eta_all_day_pct_mean', ''),
                    'val_rmse_mw_mean': r.get('val_rmse_mw_mean', ''),
                    'paired_err_reduction_pct_vs_ref': pv.get(
                        'error_reduction_of_a_vs_b_pct', ''
                    ),
                    'paired_dm_p_vs_ref': pv.get('dm_p_a_better_than_b', ''),
                })

    @staticmethod
    def _write_summary_md(path: Path, rows: list[dict]) -> None:
        """Write human-readable English markdown summary table."""
        lines = [
            '# Experiment Summary',
            '',
            'Role labels distinguish pretrained LLM arms from NON_LLM_CONTROL, '
            'RANDOM_INIT_LLM and EXTERNAL_FIELD_BASELINE entries.',
            'Regimes and scalers use source-only training statistics unless an '
            'arm is explicitly tagged LEAKAGE_RISK_DIAGNOSTIC.',
            '',
            '| Exp | Arm | Label | RMSE | nRMSE | ErrRed | DM p |',
            '|---|---|---|---:|---:|---:|---:|',
        ]
        for r in rows:
            ms = r.get('metrics_mean_std', {})
            pv = r.get('paired_vs_reference', {})
            lbl = r.get('model_meta', {}).get('control_label', 'EXTERNAL')
            rmse = f"{ms['rmse_mw_mean']:.4f}" if 'rmse_mw_mean' in ms else '-'
            nr_val = ms.get('nrmse_cap_all_day_pct_mean')
            nr = f'{nr_val:.4f}' if nr_val is not None else '-'
            red_val = pv.get('error_reduction_of_a_vs_b_pct')
            red = f'{red_val:.3f}' if red_val is not None else '-'
            dm_val = pv.get('dm_p_a_better_than_b')
            dmp = f'{dm_val:.4g}' if dm_val is not None else '-'
            lines.append(
                f'| {r["experiment_id"]} | {r["arm_id"]} | {lbl} '
                f'| {rmse} | {nr} | {red} | {dmp} |'
            )
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    def copy(self) -> 'ExperimentRunner':
        """Return a new runner with copied config and empty caches."""
        return ExperimentRunner(
            copy.deepcopy(self._base_cfg), self._project_dir
        )
