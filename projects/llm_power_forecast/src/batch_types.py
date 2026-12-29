# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Typed tensor containers passed between samplers, models and trainers."""

import copy
from dataclasses import dataclass

import torch


@dataclass
class ForecastBatch:
    """
    One mini-batch of day-ahead forecasting samples.

    Shapes: L=history steps, S=target steps, C=covariates, B=batch size.

    Attributes:
        hist_power: Scaled historical power inputs (B, L).
        hist_cov: Scaled historical covariates (B, L, C).
        fut_cov: Scaled future legal weather covariates (B, S, C).
        prior_unit: Physical baseline capacity-unit curve (B, S).
        target_unit: Observed capacity-unit targets (B, S).
        target_mw: Observed targets in MW (B, S).
        capacity_mw: Representative target capacity per sample (B,).
        official_mw: Official day-ahead baseline MW or NaN (B, S).
        fut_irr_wm2: Raw physical irradiance covariate in W/m2 (B, S).
        fut_ts_s: Target UTC unix timestamps (B, S) int64.
        sample_idx: Global anchor sample indices (B,) int64.
    """

    hist_power: torch.Tensor
    hist_cov: torch.Tensor
    fut_cov: torch.Tensor
    prior_unit: torch.Tensor
    target_unit: torch.Tensor
    target_mw: torch.Tensor
    capacity_mw: torch.Tensor
    official_mw: torch.Tensor
    fut_irr_wm2: torch.Tensor
    fut_ts_s: torch.Tensor
    sample_idx: torch.Tensor

    def to(self, device: torch.device) -> 'ForecastBatch':
        """
        Return a new batch moved to device without mutating self.

        Args:
            device (torch.device): Target device.

        Returns:
            ForecastBatch: New batch on target device.
        """
        return ForecastBatch(
            hist_power=self.hist_power.to(device),
            hist_cov=self.hist_cov.to(device),
            fut_cov=self.fut_cov.to(device),
            prior_unit=self.prior_unit.to(device),
            target_unit=self.target_unit.to(device),
            target_mw=self.target_mw.to(device),
            capacity_mw=self.capacity_mw.to(device),
            official_mw=self.official_mw.to(device),
            fut_irr_wm2=self.fut_irr_wm2.to(device),
            fut_ts_s=self.fut_ts_s.to(device),
            sample_idx=self.sample_idx.to(device),
        )

    def subset(self, indices: list[int]) -> 'ForecastBatch':
        """
        Return a new batch restricted to selected batch positions.

        Args:
            indices (list[int]): Positions along batch dimension.

        Returns:
            ForecastBatch: Subset batch.
        """
        idx = torch.tensor(
            indices, dtype=torch.long, device=self.hist_power.device
        )
        return ForecastBatch(
            hist_power=self.hist_power[idx],
            hist_cov=self.hist_cov[idx],
            fut_cov=self.fut_cov[idx],
            prior_unit=self.prior_unit[idx],
            target_unit=self.target_unit[idx],
            target_mw=self.target_mw[idx],
            capacity_mw=self.capacity_mw[idx],
            official_mw=self.official_mw[idx],
            fut_irr_wm2=self.fut_irr_wm2[idx],
            fut_ts_s=self.fut_ts_s[idx],
            sample_idx=self.sample_idx[idx],
        )

    def copy(self) -> 'ForecastBatch':
        """
        Return a deep copy of this batch.

        Returns:
            ForecastBatch: Deep copy.
        """
        return copy.deepcopy(self)


@dataclass
class ForecastOutput:
    """
    Model prediction outputs in capacity-unit and MW spaces.

    Attributes:
        pred_unit: Predicted capacity-unit curve (B, S).
        pred_mw: Predicted power in MW (B, S).
        gate: Gating weight or zeros/ones placeholder (B, S).
        aux: Auxiliary scalar or tensor diagnostics such as attention entropy.
    """

    pred_unit: torch.Tensor
    pred_mw: torch.Tensor
    gate: torch.Tensor
    aux: dict[str, torch.Tensor]

    def copy(self) -> 'ForecastOutput':
        """
        Return a deep copy of this output object.

        Returns:
            ForecastOutput: Deep copy.
        """
        return copy.deepcopy(self)
