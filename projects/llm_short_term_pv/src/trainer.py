# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-31
# @author yinlb
"""PyTorch trainer with masked daytime loss, early stop and fine progress."""

import copy
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .utils import load_core_file, set_seed


def _fixed_device(model: torch.nn.Module) -> bool:
    if bool(getattr(model, 'fixed_device', False)):
        return True
    branch = getattr(model, 'llm_branch', None)
    return bool(getattr(branch, 'fixed_device', False
        )) if branch is not None else False


def _ctx_txt(ctx: dict | None) -> str:
    """Return ``key=value`` tags for the milestone line, if configured."""
    if not ctx:
        return ''
    tags = []
    for k in ('slot', 'exp', 'label', 'seed', 'i', 'n'):
        if k in ctx and ctx[k] is not None:
            tags.append(f'{k}={ctx[k]}')
    return (' ' + ' '.join(tags)) if tags else ''


def _core_pb():
    """Load the shared progress helper, or None when unavailable."""
    try:
        return load_core_file('progress_bar.py', 'core_progress_bar')
    except (ImportError, FileNotFoundError):
        return None


def _gpu_util() -> int | None:
    """Return GPU utilization percent via nvidia-smi, or None on failure."""
    import subprocess
    try:
        r = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=1.0,
        )
        return int(r.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Trainer:
    """Train a PyTorch model on WindowDataset batches."""

    def __init__(self, cfg: dict, model: torch.nn.Module) -> None:
        self._cfg = copy.deepcopy(cfg)
        self._model = model
        t_cfg = self._cfg['training']
        dev = str(t_cfg['device'])
        if dev.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError(
                'CUDA requested in training.device but unavailable.')
        self._device = dev
        self._fixed_dev = _fixed_device(model)
        if not self._fixed_dev:
            self._model.to(torch.device(dev))
        else:
            branch = getattr(model, 'llm_branch', None)
            if branch is not None and hasattr(branch, 'to_train_device'):
                branch.to_train_device(dev)
            for name, child in self._model.named_children():
                if child is not branch:
                    child.to(torch.device(dev))
        self._stats = {}
        self._use_amp = bool(t_cfg['amp']) and dev.startswith('cuda')
        self._clip = float(t_cfg['clip_grad_norm'])

    @property
    def stats(self) -> dict:
        """Last fit/predict wall-clock and VRAM statistics."""
        return dict(self._stats)

    @property
    def model(self) -> torch.nn.Module:
        return self._model

    def _loss(self, pred: torch.Tensor, y: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
        if bool(self._cfg['target']['loss_daytime_only']):
            w = mask.float()
        else:
            w = torch.ones_like(mask)
        se = (pred - y.float()) ** 2
        return (w * se).sum() / w.sum().clamp(min=1.0)

    def _loader(self, ds, batch_size: int, shuffle: bool) -> DataLoader:
        t_cfg = self._cfg['training']
        return DataLoader(
            ds, batch_size=int(batch_size), shuffle=shuffle,
            num_workers=int(t_cfg['num_workers']), drop_last=False,
        )

    def _train_epoch(self, loader, opt, scaler_amp, bar,
                     lr_sched=None, prog=None) -> float:
        """Run one epoch; ``bar`` is a TTY bar, ``prog`` the milestone state."""
        self._model.train()
        tot_loss, n_seen = 0.0, 0
        n_batches = max(len(loader), 1)
        mark = max(1, n_batches // 10)
        if prog is not None:
            prog['mark'] = mark
        accum = max(1, int(self._cfg['training'].get(
            'grad_accum_steps', 1) or 1))
        n_b = len(loader)
        for b_i, batch in enumerate(loader, start=1):
            xb = {
                k: v.to(self._device) for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }
            if (b_i - 1) % accum == 0:
                opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=self._use_amp):
                pred = self._model(xb)
                loss = self._loss(pred, xb['y'], xb['mask'])
            loss = loss / float(accum)
            if self._use_amp:
                scaler_amp.scale(loss).backward()
            else:
                loss.backward()
            step_now = (b_i % accum == 0) or (b_i == n_b)
            if step_now:
                if self._use_amp:
                    scaler_amp.unscale_(opt)
                if self._clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self._model.parameters()
                         if p.requires_grad], self._clip)
                if self._use_amp:
                    scaler_amp.step(opt)
                    scaler_amp.update()
                else:
                    opt.step()
                if lr_sched is not None:
                    lr_sched.step()
            tot_loss += float(loss.detach().item()) * accum * int(
                xb['x'].shape[0])
            n_seen += int(xb['x'].shape[0])
            mean_l = tot_loss / max(n_seen, 1)
            if bar is not None:
                bar.update(1)
                if hasattr(bar, 'set_postfix'):
                    bar.set_postfix(loss=f'{mean_l:.5f}')
                if b_i % (mark * 2) == 0 or b_i == n_batches:
                    bar.write(
                        f'  batch={b_i}/{n_batches} loss={mean_l:.5f}',
                        file=sys.stderr,
                    )
            elif prog is not None and (
                    b_i % mark == 0 or b_i == n_batches):
                frac = (prog['ep'] - 1 + b_i / n_batches) / prog['epochs']
                spent = time.perf_counter() - prog['start']
                if prog['est'] > 0:
                    eta = prog['t0'] + prog['est'] * frac - time.time()
                else:
                    eta = (spent / max(prog['ep'] - 1 + b_i / n_batches, 1e-9)
                           * prog['epochs'] - spent)
                prog['pb'].emit_milestone(
                    f"{prog['desc']} ep {prog['ep']}/{prog['epochs']} "
                    f"batch {b_i}/{n_batches} total={frac * 100:.1f}% "
                    f"eta={max(0.0, eta):.0f}s loss={mean_l:.5f}",
                    spent, _gpu_util(),
                    extra=(f"epoch_pct={100.0 * b_i / n_batches:.0f}%"
                           + _ctx_txt(prog.get('ctx'))),
                )
        return tot_loss / max(n_seen, 1)

    def _eval_loss(self, ds) -> float:
        self._model.eval()
        loader = self._loader(ds, self._cfg[
                'training']['eval_batch_size'], False)
        tot, n_seen = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                xb = {k: v.to(self._device) for k, v in batch.items()
                      if isinstance(v, torch.Tensor)}
                pred = self._model(xb)
                loss = self._loss(pred, xb['y'], xb['mask'])
                tot += float(loss.item()) * int(xb['x'].shape[0])
                n_seen += int(xb['x'].shape[0])
        return tot / max(n_seen, 1)

    def fit(self, train_ds, val_ds, desc: str = 'train',
            seed: int | None = None, snap_cb=None, snap_after=None) -> dict:
        """Fit model with early stopping on validation loss."""
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t_cfg = self._cfg['training']
        if seed is not None:
            set_seed(int(seed))
        params = [p for p in self._model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            params, lr=float(
                t_cfg[
                    'learning_rate']), weight_decay=float(
                t_cfg['weight_decay']))
        scaler_amp = torch.amp.GradScaler('cuda', enabled=self._use_amp)
        epochs = int(t_cfg['epochs'])
        patience = int(t_cfg['patience'])
        warmup_ratio = float(t_cfg['warmup_ratio'])
        batch_size = int(t_cfg['batch_size'])
        accum = int(t_cfg.get('grad_accum_steps', 1) or 1)
        accum = max(1, accum)
        steps_per_epoch = max(
            (len(train_ds) + batch_size * accum - 1) // (batch_size * accum),
            1)
        warmup_steps = int(round(
            warmup_ratio * epochs * steps_per_epoch))
        cos = bool(t_cfg.get('lr_schedule', 'const') == 'cosine')
        lr_sched = None
        if warmup_steps > 0 or cos:
            def _lr_lambda(step: int) -> float:
                total = max(warmup_steps + epochs * steps_per_epoch, 1)
                if step < warmup_steps:
                    return float(step + 1) / float(warmup_steps)
                if not cos:
                    return 1.0
                prog_t = float(step - warmup_steps) / float(
                    max(epochs * steps_per_epoch, 1))
                prog_t = min(prog_t, 1.0)
                return 0.5 * (1.0 + np.cos(np.pi * prog_t))
            lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
        best_loss, best_ep, bad = float('inf'), -1, 0
        best_state = None
        tr_hist, va_hist = [], []
        pb = _core_pb()
        prog = None
        if pb is not None:
            prog = {'pb': pb, 'desc': desc, 'epochs': epochs,
                    'ep': 0, 'start': t0, 't0': time.time(), 'est': 0.0,
                    'ctx': None}
        for ep in range(1, epochs + 1):
            train_loader = self._loader(train_ds, t_cfg['batch_size'], True)
            n_batches = max(len(train_loader), 1)
            bar = (pb.describe_bar(n_batches, f'{desc} ep{ep}')
                   if (pb and sys.stderr.isatty()) else None)
            if prog is not None:
                prog['ep'] = ep
                if ep == 1:
                    pb.emit_milestone(
                        f'{desc} ep {ep}/{epochs} start',
                        time.perf_counter() - t0, _gpu_util(),
                        extra='stage=epoch')
            try:
                tr_loss = self._train_epoch(
                    train_loader, opt, scaler_amp, bar, lr_sched, prog)
            finally:
                if bar is not None:
                    bar.close()
            if snap_cb is not None and snap_after is not None and \
                    ep in snap_after:
                snap_cb(ep)
            va_loss = self._eval_loss(val_ds)
            tr_hist.append(tr_loss)
            va_hist.append(va_loss)
            msg = f'[{desc}] ep {ep}/{epochs} tr={tr_loss:.6f} va={va_loss:.6f}'
            print(msg, flush=True)
            if pb is not None:
                frac = ep / epochs
                el = time.perf_counter() - t0
                if prog['est'] > 0:
                    eta = max(0.0, prog['t0'] + prog['est'] * frac
                              - time.time())
                elif ep > 1:
                    eta = el / (ep - 1) * (epochs - ep)
                else:
                    eta = 0.0
                pb.emit_milestone(
                    f'{desc} ep {ep}/{epochs} total={frac * 100:.1f}% '
                    f'eta={eta:.0f}s tr={tr_loss:.5f} va={va_loss:.5f}',
                    el, _gpu_util(),
                    extra='epoch_pct=100%' + _ctx_txt(prog.get('ctx')))
            if va_loss < best_loss - 1e-7:
                best_loss, best_ep, bad = va_loss, ep, 0
                best_state = copy.deepcopy(self._model.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    print(f'[{desc}] early stop at epoch {ep} '
                          f'(best {best_ep})', flush=True)
                    break
        if best_state is not None:
            self._model.load_state_dict(best_state)
        fit_s = time.perf_counter() - t0
        peak = (torch.cuda.max_memory_allocated() / 1e9
                if torch.cuda.is_available() else 0.0)
        self._stats.update({
            'fit_seconds': fit_s, 'fit_peak_vram_gb': peak,
            'learning_rate': float(t_cfg['learning_rate']),
            'weight_decay': float(t_cfg['weight_decay']),
            'configured_epochs': int(t_cfg['epochs']),
            'configured_patience': int(t_cfg['patience']),
            'configured_batch_size': int(t_cfg['batch_size']),
            'grad_accum_steps': accum,
            'lr_schedule': str(t_cfg.get('lr_schedule', 'const')),
        })
        return {'best_epoch': int(best_ep), 'best_val_loss': float(
                best_loss), 'train_loss': tr_hist, 'val_loss': va_hist,
                'fit_seconds': fit_s, 'fit_peak_vram_gb': peak,
                'learning_rate': float(t_cfg['learning_rate']),
                'weight_decay': float(t_cfg['weight_decay']),
                'batch_size': int(t_cfg['batch_size']),
                'grad_accum_steps': accum,
                'lr_schedule': str(t_cfg.get('lr_schedule', 'const')),
                'configured_epochs': int(t_cfg['epochs']),
                'configured_patience': int(t_cfg['patience'])}

    def predict(self, ds) -> np.ndarray:
        """Predict on dataset in sample order, clipped to target bounds."""
        import time
        self._model.eval()
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        loader = self._loader(ds, self._cfg[
                'training']['eval_batch_size'], False)
        out = []
        t_cfg = self._cfg['training']
        use_amp = self._use_amp
        with torch.no_grad():
            for batch in loader:
                xb = {k: v.to(self._device) for k, v in batch.items()
                      if isinstance(v, torch.Tensor)}
                with torch.autocast(device_type='cuda', enabled=use_amp):
                    pred = self._model(xb)
                out.append(pred.detach().float().cpu().numpy())
        arr = np.concatenate(out, axis=0
        ) if out else np.zeros((0, ds.horizon_len))
        if bool(self._cfg['target']['clip_zero']):
            arr = np.clip(arr, 0.0, float(self._cfg['target']['u_max']))
        pred_s = time.perf_counter() - t0
        peak = (torch.cuda.max_memory_allocated() / 1e9
                if torch.cuda.is_available() else 0.0)
        self._stats.update({'predict_seconds': pred_s,
                            'predict_peak_vram_gb': peak})
        return arr

    def copy(self) -> 'Trainer':
        """Return a new Trainer wrapper with copied config on same model."""
        return Trainer(self._cfg, self._model)
