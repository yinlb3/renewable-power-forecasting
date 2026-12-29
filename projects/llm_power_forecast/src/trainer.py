# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Mini-batch loader over WindowBank and training/fine-tuning routines."""

import copy
from pathlib import Path

import numpy as np
import torch

from src.batch_types import ForecastBatch
from src.models import BaseForecaster
from src.priors import PhysicalPrior
from src.preprocess import FeatureScaler
from src.sampling import WindowBank
from src.utils import Timer, format_elapsed


class BankBatchLoader:
    """
    Lightweight batch generator materializing ForecastBatch on demand.

    Avoids preallocating multi-gigabyte window tensors and shuffles positions
    reproducibly per epoch.

    Attributes:
        _bank: Source WindowBank.
        _positions: Split positions to iterate.
        _scaler: Train-fitted feature scaler.
        _prior: Train-fitted physical prior.
        _input_space: Scale of hist_power input ('unit' or 'zscore').
        _u_max: Upper unit clip.
        _clip_zero: Lower clip flag.
        _batch_size: Mini-batch size.
        _shuffle: Whether to shuffle order each epoch.
        _seed: Base random seed.
        _epoch: Epoch counter for deterministic per-epoch shuffles.
    """

    def __init__(self, bank: WindowBank, positions: np.ndarray,
                 scaler: FeatureScaler, prior: PhysicalPrior,
                 input_space: str, u_max: float, clip_zero: bool,
                 batch_size: int, shuffle: bool, seed: int) -> None:
        """
        Initialize loader settings.

        Args:
            bank (WindowBank): Window bank holding raw series views.
            positions (np.ndarray): Positions belonging to this split.
            scaler (FeatureScaler): Train-fitted scaler.
            prior (PhysicalPrior): Train-fitted physical prior.
            input_space (str): 'unit' or 'zscore' input scale for hist_power.
            u_max (float): Upper unit clip.
            clip_zero (bool): Lower zero clip flag.
            batch_size (int): Number of windows per batch.
            shuffle (bool): Whether to shuffle sample order per epoch.
            seed (int): Base shuffle seed.
        """
        self._bank = bank
        self._positions = np.asarray(positions, dtype=np.int64).copy()
        self._scaler = scaler
        self._prior = prior
        self._input_space = str(input_space)
        self._u_max = float(u_max)
        self._clip_zero = bool(clip_zero)
        self._batch_size = max(1, int(batch_size))
        self._shuffle = bool(shuffle)
        self._seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        """Return number of batches per epoch."""
        return int(np.ceil(len(self._positions) / self._batch_size))

    def __iter__(self):
        """Yield ForecastBatch objects for one epoch."""
        pos = self._positions.copy()
        if self._shuffle:
            rng = np.random.default_rng(self._seed + self._epoch)
            pos = rng.permutation(pos)
        self._epoch += 1
        step = self._batch_size
        for start in range(0, len(pos), step):
            sub = pos[start:start + step]
            yield self._bank.build_batch(
                sub, self._scaler, self._prior, self._input_space,
                self._u_max, self._clip_zero,
            )

    def copy(self) -> 'BankBatchLoader':
        """Return deep copy of loader configuration (excluding epoch state)."""
        out = copy.deepcopy(self)
        out._epoch = 0
        return out


class ForecastTrainer:
    """
    Standard supervised training, early stopping and inference loop.

    Trains on physical capacity-unit target space so model objectives are
    directly comparable across paper z-score and unit-space models.

    Attributes:
        _model: BaseForecaster model instance.
        _t: training section of configuration.
        _device: Torch device used for training and inference.
    """

    def __init__(self, model: BaseForecaster, cfg_training: dict,
                 device: torch.device) -> None:
        """
        Initialize trainer state.

        Args:
            model (BaseForecaster): Model to optimize.
            cfg_training (dict): training section of config.yaml.
            device (torch.device): Target torch device.
        """
        self._model = model
        self._t = copy.deepcopy(cfg_training)
        self._device = device
        self._model.to(self._device)

    def _criterion(self, pred: torch.Tensor,
                   target: torch.Tensor) -> torch.Tensor:
        """Compute configured loss function on unit-space curves."""
        kind = self._t['loss_kind']
        if kind == 'mse':
            return torch.mean((pred - target) ** 2)
        if kind == 'mae':
            return torch.mean(torch.abs(pred - target))
        if kind == 'huber':
            return torch.mean(torch.nn.functional.huber_loss(
                pred, target, delta=float(self._t['huber_delta'])
            ))
        raise ValueError(f"Unknown training.loss_kind: {kind}")

    def _make_optimizer(self, params, lr: float):
        """Build AdamW or SGD optimizer by config."""
        name = self._t['optimizer']
        if name == 'adamw':
            return torch.optim.AdamW(
                params, lr=float(lr),
                weight_decay=float(self._t['weight_decay']),
            )
        if name == 'sgd':
            return torch.optim.SGD(params, lr=float(lr))
        raise ValueError(f"Unknown training.optimizer: {name}")

    def _val_loss(self, val_loader: BankBatchLoader) -> float:
        """Compute mean validation loss without gradients."""
        self._model.eval()
        total_loss = 0.0
        total_n = 0
        with torch.no_grad():
            for b in val_loader:
                bd = b.to(self._device)
                out = self._model(bd)
                loss = self._criterion(out.pred_unit, bd.target_unit)
                bs = int(bd.hist_cov.shape[0])
                total_loss += float(loss.item()) * bs
                total_n += bs
        return total_loss / max(total_n, 1)

    def fit(self, train_loader: BankBatchLoader,
            val_loader: BankBatchLoader, save_dir: Path | None) -> dict:
        """
        Train model with optional early stopping and restore best weights.

        Args:
            train_loader (BankBatchLoader): Training mini-batch generator.
            val_loader (BankBatchLoader): Validation mini-batch generator.
            save_dir (Path | None): Newly created directory for checkpoint.

        Returns:
            dict: Training history summary dictionary.
        """
        lr = float(self._t['learning_rate'])
        opt = self._make_optimizer(
            [p for p in self._model.parameters() if p.requires_grad], lr
        )
        epochs = int(self._t['epochs'])
        use_es = bool(self._t['use_early_stopping'])
        patience = int(self._t['early_stopping_patience'])
        best_val = float('inf')
        best_state = None
        best_epoch = 0
        stale = 0
        timer = Timer()

        for ep in range(1, epochs + 1):
            ep_timer = Timer()
            self._model.train()
            train_sum = 0.0
            train_n = 0
            for b in train_loader:
                bd = b.to(self._device)
                opt.zero_grad(set_to_none=True)
                out = self._model(bd)
                loss = self._criterion(out.pred_unit, bd.target_unit)
                loss.backward()
                clip_norm = float(self._t['grad_clip_norm'])
                if clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self._model.parameters(), clip_norm
                    )
                opt.step()
                bs = int(bd.hist_cov.shape[0])
                train_sum += float(loss.item()) * bs
                train_n += bs
            val_loss = self._val_loss(val_loader)
            print(
                f'  [Epoch {ep}/{epochs}] '
                f'train_loss={train_sum / max(train_n, 1):.6f} '
                f'val_loss={val_loss:.6f} '
                f'time={format_elapsed(ep_timer.elapsed())}',
                flush=True,
            )
            if val_loss < best_val - 1e-7:
                best_val = val_loss
                best_epoch = ep
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self._model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
            if use_es and stale >= patience:
                print(
                    f'  Early stopping at epoch {ep} (patience={patience}).',
                    flush=True,
                )
                break

        if best_state is not None:
            self._model.load_state_dict(best_state)
        if save_dir is not None and best_state is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, Path(save_dir) / 'model_best.pt')
        self._model.eval()
        return {
            'best_val_loss_unit': float(
                best_val if np.isfinite(best_val) else 0.0
            ),
            'best_epoch': int(best_epoch),
            'epochs_ran': int(ep),
            'train_seconds': float(timer.elapsed()),
        }

    def finetune(self, few_loader: BankBatchLoader,
                 epochs: int, lr: float,
                 trainable_substrings: list[str]) -> dict:
        """
        Fine-tune only parameters matching explicit name substrings.

        Used for few-shot target-domain adaptation with frozen LLM body.

        Args:
            few_loader (BankBatchLoader): Target-domain few-shot loader.
            epochs (int): Fine-tuning epochs.
            lr (float): Fine-tuning learning rate.
            trainable_substrings (list[str]): Name patterns to unfreeze.

        Returns:
            dict: Fine-tuning summary metadata.
        """
        orig_flags = {
            name: p.requires_grad
            for name, p in self._model.named_parameters()
        }
        for name, p in self._model.named_parameters():
            p.requires_grad = any(sub in name for sub in trainable_substrings)
        params = [p for p in self._model.parameters() if p.requires_grad]
        if not params:
            for name, p in self._model.named_parameters():
                p.requires_grad = orig_flags[name]
            raise RuntimeError(
                f'No params matched fine-tune patterns: {trainable_substrings}'
            )
        opt = self._make_optimizer(params, lr)
        n_trained = int(sum(p.numel() for p in params))
        timer = Timer()
        losses = []
        for ep in range(1, int(epochs) + 1):
            self._model.train()
            ep_sum = 0.0
            ep_n = 0
            for b in few_loader:
                bd = b.to(self._device)
                opt.zero_grad(set_to_none=True)
                out = self._model(bd)
                loss = self._criterion(out.pred_unit, bd.target_unit)
                loss.backward()
                opt.step()
                bs = int(bd.hist_cov.shape[0])
                ep_sum += float(loss.item()) * bs
                ep_n += bs
            mean_l = ep_sum / max(ep_n, 1)
            losses.append(mean_l)
            print(f'  [Finetune {ep}/{epochs}] loss={mean_l:.6f}', flush=True)
        return {
            'finetune_trainable_params': n_trained,
            'finetune_losses': losses,
            'finetune_seconds': float(timer.elapsed()),
        }

    def predict(self, data_loader: BankBatchLoader) -> dict[str, np.ndarray]:
        """
        Run inference and concatenate numpy float64/float32 outputs.

        Args:
            data_loader (BankBatchLoader): Inference loader.

        Returns:
            dict[str, np.ndarray]: Stacked arrays keyed by field names.
        """
        self._model.eval()
        buckets: dict[str, list[np.ndarray]] = {
            'pred_unit': [], 'pred_mw': [], 'target_unit': [], 'target_mw': [],
            'cap_mw': [], 'official_mw': [],
            'prior_unit': [], 'fut_irr_wm2': [],
            'fut_ts_s': [], 'gate': [], 'attn_entropy': [],
        }
        with torch.no_grad():
            for b in data_loader:
                bd = b.to(self._device)
                out = self._model(bd)
                pu_arr = out.pred_unit.detach().cpu().numpy()
                buckets['pred_unit'].append(pu_arr)
                buckets['pred_mw'].append(out.pred_mw.detach().cpu().numpy())
                buckets['target_unit'].append(bd.target_unit.cpu().numpy())
                buckets['target_mw'].append(bd.target_mw.cpu().numpy())
                buckets['cap_mw'].append(bd.capacity_mw.cpu().numpy())
                buckets['official_mw'].append(bd.official_mw.cpu().numpy())
                buckets['prior_unit'].append(bd.prior_unit.cpu().numpy())
                buckets['fut_irr_wm2'].append(bd.fut_irr_wm2.cpu().numpy())
                buckets['fut_ts_s'].append(bd.fut_ts_s.cpu().numpy())
                buckets['gate'].append(out.gate.detach().cpu().numpy())
                if 'attn_norm_entropy' in out.aux:
                    ent = out.aux['attn_norm_entropy'].detach().cpu().numpy()
                    buckets['attn_entropy'].append(np.asarray(ent).reshape(-1))
        merged = {}
        for k, vals in buckets.items():
            if vals:
                merged[k] = np.concatenate(vals, axis=0)
        return merged

    def copy(self) -> 'ForecastTrainer':
        """Return deep copy metadata wrapper (model deep copy)."""
        return ForecastTrainer(
            self._model.copy(), copy.deepcopy(self._t), self._device
        )
