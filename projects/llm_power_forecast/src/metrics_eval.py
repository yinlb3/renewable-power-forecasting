# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Paper-compatible metrics, capacity nRMSE, HAC DM test and block bootstrap.

Main paper formulas (PDF p.5 and p.9):
  Eq.17 E_MA = mean(|y - yhat|) in MW
  Eq.18 E_RMS = sqrt(mean((y - yhat)^2)) in MW (not capacity-normalized)
  Eq.19 eta   = (1 - sqrt(mean(((y - yhat)/y_max)^2))) * 100% where y_max is
                regional installed capacity (all-day including night)
  Eq.20 dE    = (E1 - E2) / E1 * 100%
  Eq.21-22 DM statistic on loss differences with HAC variance and one-sided p
  Eq.24 dE_RMS^zero = (E2/y2 - E1/y1)/(E1/y1) * 100%
"""

import copy
import math

import numpy as np


def rmse_val(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute RMSE in float64."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yt - yp
    return float(np.sqrt(np.mean(diff ** 2)))


def mae_val(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute MAE in float64."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yt - yp
    return float(np.mean(np.abs(diff)))


def nrmse_cap_pct(y_true: np.ndarray, y_pred: np.ndarray,
                  cap_ref: float) -> float:
    """Compute capacity-normalized RMSE in percent."""
    return 100.0 * rmse_val(y_true, y_pred) / max(float(cap_ref), 1e-6)


def eta_paper_pct(y_true: np.ndarray, y_pred: np.ndarray,
                  cap_ref: float) -> float:
    """Compute main-paper accuracy eta (Eq. 19) in percent."""
    return 100.0 - nrmse_cap_pct(y_true, y_pred, cap_ref)


def dm_oneway(y_true: np.ndarray, pred1: np.ndarray, pred2: np.ndarray,
              daily_aggregate: bool, hac_lag: int) -> tuple[float, float]:
    """
    One-sided Diebold-Mariano test for H0: model1 error >= model2 error.

    Args:
        y_true (np.ndarray): True values (N, S).
        pred1 (np.ndarray): Candidate model predictions (N, S).
        pred2 (np.ndarray): Reference model predictions (N, S).
        daily_aggregate (bool): Aggregate squared errors over horizon per
            sample (daily unit) before computing mean loss difference.
        hac_lag (int): Bartlett Newey-West lag order (0 = iid variance).

    Returns:
        tuple[float, float]: (one-sided p-value that pred1 is better, DM stat).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    se1 = (yt - np.asarray(pred1, dtype=np.float64)) ** 2
    se2 = (yt - np.asarray(pred2, dtype=np.float64)) ** 2
    loss_diff = se1 - se2
    diff = loss_diff.mean(axis=-1) if daily_aggregate else loss_diff.reshape(-1)
    n = int(diff.shape[0])
    if n < 2:
        return 1.0, 0.0
    mean_d = float(np.mean(diff))
    centered = diff - mean_d
    gamma0 = float(np.dot(centered, centered) / n)
    s_hat = gamma0
    lag = min(max(0, int(hac_lag)), n - 1)
    for l_k in range(1, lag + 1):
        cov_l = float(np.dot(centered[l_k:], centered[:-l_k]) / n)
        weight = 1.0 - l_k / float(lag + 1)
        s_hat += 2.0 * weight * cov_l
    s_hat = max(s_hat, 1e-12)
    dm_stat = mean_d / math.sqrt(s_hat / float(n))
    p_val = 0.5 * math.erfc(-dm_stat / math.sqrt(2.0))
    return float(p_val), float(dm_stat)


def block_bootstrap_rmse_diff(y_true: np.ndarray, pred_a: np.ndarray,
                              pred_b: np.ndarray, n_boot: int, seed: int,
                              ci_level: float) -> tuple[float, float, float]:
    """
    Calendar-day (sample-day) block bootstrap of RMSE(a) - RMSE(b).

    Resamples target days (samples) jointly for both models so paired
    day structure is preserved. Uses per-sample MSE precomputation to keep
    memory bounded.

    Args:
        y_true (np.ndarray): True MW values (N, S).
        pred_a (np.ndarray): Model A MW predictions (N, S).
        pred_b (np.ndarray): Model B MW predictions (N, S).
        n_boot (int): Bootstrap resample count.
        seed (int): Random seed.
        ci_level (float): Central interval level in (0, 1), e.g. 0.95.

    Returns:
        tuple[float, float, float]: (point diff, ci_low, ci_high) in MW.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    se_a = ((yt - np.asarray(pred_a, dtype=np.float64)) ** 2).mean(axis=-1)
    se_b = ((yt - np.asarray(pred_b, dtype=np.float64)) ** 2).mean(axis=-1)
    ma, mb = float(np.mean(se_a)), float(np.mean(se_b))
    point = float(math.sqrt(ma) - math.sqrt(mb))
    n = se_a.shape[0]
    rng = np.random.default_rng(int(seed))
    n_draw = max(10, int(n_boot))
    means_a = np.empty(n_draw, dtype=np.float64)
    means_b = np.empty(n_draw, dtype=np.float64)
    chunk = 100
    done = 0
    while done < n_draw:
        cur = min(chunk, n_draw - done)
        idx = rng.integers(0, n, size=(cur, n))
        means_a[done:done + cur] = se_a[idx].mean(axis=1)
        means_b[done:done + cur] = se_b[idx].mean(axis=1)
        done += cur
    diffs = np.sqrt(means_a) - np.sqrt(means_b)
    alpha = (1.0 - float(ci_level)) / 2.0 * 100.0
    lo = float(np.percentile(diffs, alpha))
    hi = float(np.percentile(diffs, 100.0 - alpha))
    return point, lo, hi


class ForecastEvaluator:
    """
    Computes paper-compatible, normalized and stratified forecast metrics.

    Attributes:
        _cfg_metrics: metrics section of configuration.
        _profiler: ScenarioProfiler for regime labels and physical weights.
        _cap_ref: Fitted reference capacity (mean of train/test set capacity
            set at evaluation time explicitly via set_reference_capacity).
    """

    def __init__(self, cfg_metrics: dict, profiler: object) -> None:
        """
        Initialize evaluator settings.

        Args:
            cfg_metrics (dict): metrics section from config.yaml.
            profiler (object): ScenarioProfiler instance (no circular import).
        """
        self._m = copy.deepcopy(cfg_metrics)
        self._profiler = profiler

    def basic_metrics(self, y_true_mw: np.ndarray, pred_mw: np.ndarray,
                      cap_arr: np.ndarray,
                      prior_unit: np.ndarray) -> dict:
        """
        Compute overall all-day and auxiliary daytime metric sets.

        Returns dict with paper_* and cap-normalized keys distinctly named so
        all-day capacity-based eta is never confused with daytime nRMSE.

        Args:
            y_true_mw (np.ndarray): Observed MW (N, S).
            pred_mw (np.ndarray): Predicted MW (N, S).
            cap_arr (np.ndarray): Per-sample representative capacity (N,).
            prior_unit (np.ndarray): Prior curve for daytime mask (N, S).

        Returns:
            dict: Metric dictionary.
        """
        yt = np.asarray(y_true_mw, dtype=np.float64)
        yp = np.asarray(pred_mw, dtype=np.float64)
        cap_ref = float(np.mean(cap_arr))
        thr = float(self._m['daytime_clear_threshold'])
        day_mask = np.asarray(prior_unit) > thr
        out = {
            'mae_mw': mae_val(yt, yp),
            'rmse_mw': rmse_val(yt, yp),
            'eta_all_day_pct': eta_paper_pct(yt, yp, cap_ref),
            'nrmse_cap_all_day_pct': nrmse_cap_pct(yt, yp, cap_ref),
            'capacity_ref_mw': cap_ref,
            'n_target_values': int(yt.size),
        }
        if np.any(day_mask):
            out['rmse_daytime_mw'] = rmse_val(yt[day_mask], yp[day_mask])
            cap_mat = np.broadcast_to(np.asarray(cap_arr)[:, None], yt.shape)
            rel_err = (yt[day_mask] - yp[day_mask]) / cap_mat[day_mask]
            out['nrmse_cap_daytime_pct'] = float(
                np.sqrt(np.mean(rel_err ** 2)) * 100.0
            )
        return out

    def evaluate_results(self, res: dict[str, np.ndarray]) -> dict:
        """
        Compute full evaluation including regimes and diagnostics.

        Args:
            res (dict[str, np.ndarray]): Collected arrays with pred_mw,
                target_mw, cap_mw, prior_unit, fut_irr_wm2, and optional gate
                and attn_entropy arrays.

        Returns:
            dict: Structured evaluation dictionary.
        """
        yt = res['target_mw']
        yp = res['pred_mw']
        out = self.basic_metrics(yt, yp, res['cap_mw'], res['prior_unit'])
        if 'gate' in res and np.isfinite(res['gate']).any():
            out['mean_gate'] = float(np.mean(res['gate']))
        if 'attn_entropy' in res and np.isfinite(res['attn_entropy']).any():
            out['attn_norm_entropy_mean'] = float(np.mean(res['attn_entropy']))

        labels = self._profiler.regime_labels(
            res['fut_irr_wm2'], res['prior_unit']
        )
        unique_labels = sorted(set(labels))
        regime_out = {}
        label_arr = np.asarray(labels)
        for reg in unique_labels:
            sel = label_arr == reg
            bm = self.basic_metrics(
                yt[sel], yp[sel], res['cap_mw'][sel], res['prior_unit'][sel]
            )
            regime_out[reg] = {'n_samples': int(np.sum(sel)), **bm}
        out['by_weather_regime'] = regime_out
        return out

    def compare_two_models(self, res_a: dict[str, np.ndarray],
                          res_b: dict[str, np.ndarray]) -> dict:
        """
        Paired comparison where positive delta_e means model A beats model B.

        Args:
            res_a (dict[str, np.ndarray]): Candidate model arrays (A).
            res_b (dict[str, np.ndarray]): Reference model arrays (B).

        Returns:
            dict: RMSE difference, error reduction % and bootstrap/DM stats.
        """
        yt = res_a['target_mw']
        ya = res_a['pred_mw']
        yb = res_b['pred_mw']
        rmse_a = rmse_val(yt, ya)
        rmse_b = rmse_val(yt, yb)
        p_dm, dm_stat = dm_oneway(
            yt, ya, yb,
            bool(self._m['dm_daily_aggregate']), int(self._m['dm_hac_lag']),
        )
        diff, lo, hi = block_bootstrap_rmse_diff(
            yt, ya, yb, int(self._m['bootstrap_resamples']),
            int(self._m['bootstrap_seed']), float(self._m['bootstrap_ci']),
        )
        return {
            'rmse_a_minus_b_mw': float(rmse_a - rmse_b),
            'error_reduction_of_a_vs_b_pct': float(
                (rmse_b - rmse_a) / max(rmse_b, 1e-9) * 100.0
            ),
            'mae_error_reduction_of_a_vs_b_pct': float(
                (mae_val(yt, yb) - mae_val(yt, ya))
                / max(mae_val(yt, yb), 1e-9) * 100.0
            ),
            'dm_stat_a_vs_b': dm_stat,
            'dm_p_a_better_than_b': p_dm,
            'bootstrap_rmse_diff_mw_mean': diff,
            'bootstrap_ci_low_mw': lo,
            'bootstrap_ci_high_mw': hi,
            'bootstrap_ci_excludes_zero': bool(lo > 0.0 or hi < 0.0),
        }

    def cross_domain_error_increase(self, e_rms_base: float, y1_cap: float,
                                    e_rms_zero: float, y2_cap: float) -> float:
        """
        Compute paper Eq. (24) capacity-normalized zero-shot error increase %.

        Args:
            e_rms_base (float): Base-domain RMSE in MW E1.
            y1_cap (float): Base-domain installed capacity y_max^(1).
            e_rms_zero (float): Zero-shot target-domain RMSE in MW E2.
            y2_cap (float): Target-domain installed capacity y_max^(2).

        Returns:
            float: Relative RMSE increase in percent.
        """
        n1 = float(e_rms_base) / max(float(y1_cap), 1e-6)
        n2 = float(e_rms_zero) / max(float(y2_cap), 1e-6)
        return float((n2 - n1) / max(n1, 1e-12) * 100.0)

    def copy(self) -> 'ForecastEvaluator':
        """Return deep copy of evaluator."""
        return copy.deepcopy(self)
