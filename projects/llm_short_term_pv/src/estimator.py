# -*- coding: utf-8 -*-
# Founded: 2026-12-30
# Modified: 2026-12-30
# @author yinlb
"""Extrapolate full experiment wall-clock from feasibility-test timing."""

import json
from pathlib import Path

import pandas as pd


class RunTimeEstimator:
    """Estimate full-run time from observed per-run timing rows."""

    def __init__(self, cfg: dict) -> None:
        self._cfg = cfg
        e_cfg = cfg.get('estimates', {})
        self._enabled = bool(e_cfg.get('enabled', True))
        self._out_dir = Path(str(e_cfg.get('out_dir', 'reports/estimates')))

    @property
    def enabled(self) -> bool:
        """Whether estimation output is enabled in config."""
        return self._enabled

    @staticmethod
    def _rate(row: pd.Series) -> dict:
        """Compute per-epoch seconds and per-sample seconds from a row."""
        epochs = max(float(row.get('epochs_ran', 0) or 0), 1.0)
        n_train = max(float(row.get('n_train_samples', 0) or 0), 1.0)
        n_test = max(float(row.get('n_test_samples', 0) or 0), 1.0)
        fit_s = float(row.get('train_seconds', 0.0) or 0.0)
        pred_s = float(row.get('predict_seconds', 0.0) or 0.0)
        return {
            'sec_per_epoch': fit_s / epochs,
            'sec_per_sample_epoch': fit_s / (epochs * n_train),
            'predict_sec_per_sample': pred_s / n_test,
        }

    def estimate(self, run_dir: Path) -> dict:
        """Read exp*_timing.csv in run_dir and build a full-run estimate."""
        rows = []
        for path in sorted(Path(run_dir).glob('exp*_timing.csv')):
            exp = path.name.replace('_timing.csv', '')
            df = pd.read_csv(path)
            df['experiment'] = exp
            rows.append(df)
        if not rows:
            return {}
        timing = pd.concat(rows, ignore_index=True)
        full_epochs = int(self._cfg['training']['epochs'])
        full_seeds = len(self._cfg['training']['seeds'])
        rates = {}
        for _, r in timing.iterrows():
            key = str(r['model'])
            if key in rates and rates[key]['sec_per_sample_epoch'] > 0:
                continue
            rates[key] = self._rate(r)

        # Count entries per experiment from the static plan when available.
        labels_by_exp = {}
        try:
            from .experiments import build_plan
            plan = build_plan(self._cfg)
            for eid, spec in plan.items():
                labels_by_exp[f'exp{eid}'] = [
                    e['label'] for e in spec['entries']]
        except (KeyError, ValueError):
            labels_by_exp = {}

        per_variant = {}
        for model, rate in rates.items():
            # Scale observed epoch cost to full epochs and 3-seed repetition.
            full_fit = rate['sec_per_epoch'] * full_epochs * full_seeds
            full_pred = rate['predict_sec_per_sample'] * max(
                int(timing.loc[timing['model'] == model, 'n_test_samples']
                    .max()), 1) * full_seeds
            per_variant[model] = {
                'full_train_seconds': round(full_fit, 1),
                'full_predict_seconds': round(full_pred, 1),
                'peak_vram_gb': round(float(timing.loc[
                    timing['model'] == model, 'peak_vram_gb'].max()), 2),
            }

        exp_totals = {}
        for exp, labels in labels_by_exp.items():
            if not labels:
                continue
            sec = 0.0
            for lb in labels:
                base = lb.replace('_nwp', '').replace('_hist', '')
                hit = per_variant.get(lb) or per_variant.get(base)
                if hit:
                    sec += hit['full_train_seconds'] + hit[
                        'full_predict_seconds']
            exp_totals[exp] = round(sec, 1)

        result = {
            'basis': {
                'source_dir': str(run_dir),
                'full_epochs': full_epochs,
                'full_seeds': full_seeds,
                'note': 'Linear extrapolation from feasibility-test '
                        'timing; early stopping and data loading may '
                        'shorten real runs.',
            },
            'per_model': per_variant,
            'per_experiment_seconds': exp_totals,
            'total_seconds': round(sum(exp_totals.values()), 1),
        }
        return result

    def write(self, result: dict, run_name: str) -> Path:
        """Persist estimate JSON and markdown table under out_dir."""
        self._out_dir.mkdir(parents=True, exist_ok=True)
        stem = f'estimate_{run_name}'
        jp = self._out_dir / f'{stem}.json'
        jp.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        lines = ['# Runtime estimate', '',
                 f'- source: `{result["basis"]["source_dir"]}`',
                 f'- full epochs: {result["basis"]["full_epochs"]}, '
                 f'seeds: {result["basis"]["full_seeds"]}', '',
                 '| model | train (s) | predict (s) | peak VRAM (GB) |',
                 '|---|---|---|---|']
        for m, v in sorted(result['per_model'].items()):
            lines.append(
                f"| {m} | {v['full_train_seconds']} | "
                f"{v['full_predict_seconds']} | {v['peak_vram_gb']} |")
        lines += ['', '| experiment | estimated seconds |', '|---|---|']
        for e, s in sorted(result['per_experiment_seconds'].items()):
            lines.append(f'| {e} | {s} |')
        lines.append(f"| **total** | **{result['total_seconds']}** |")
        mp = self._out_dir / f'{stem}.md'
        mp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return jp

    def copy(self) -> 'RunTimeEstimator':
        """Return an independent estimator with the same settings."""
        return RunTimeEstimator({
            'estimates': {
                'enabled': self._enabled,
                'out_dir': str(self._out_dir),
            },
        })
