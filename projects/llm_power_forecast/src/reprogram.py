# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Time-LLM style patch reprogramming and vocabulary alignment."""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchReprogrammer(nn.Module):
    """
    Reprogram channel time series into LLM word-embedding space.

    Implements main-paper Eq. (4)-(7) behavior with configurable patch_plus_two:
      - Patch with window P and stride L_S (optionally L_P = floor((L-P)/Ls)+2).
      - Linear_P to d_m projection.
      - Linear combination of original vocabulary embeddings to reduce
        vocabulary size V -> V' (trainable linear weights).
      - Multi-head cross-attention where Q comes from patch embeddings and
        K, V come from compressed vocabulary embeddings.

    Attributes:
        _patch_len: Window length P.
        _stride: Sliding distance L_S.
        _patch_plus_two: Whether to use the paper's +2 patch count formula.
        _d_m: Reprogramming feature dimension d_m.
        _heads: Number of attention heads n_H.
    """

    def __init__(self, patch_len: int, stride: int, patch_plus_two: bool,
                 d_m: int, n_heads: int, out_dim: int,
                 vocab_size: int, n_vocab: int) -> None:
        """
        Initialize reprogramming projections.

        Args:
            patch_len (int): Patch window length P.
            stride (int): Patch stride L_S.
            patch_plus_two (bool): Use floor((L-P)/Ls)+2 if True else +1.
            d_m (int): Internal reprogramming dimension d_m.
            n_heads (int): Attention head count n_H.
            out_dim (int): LLM embedding dimension D.
            vocab_size (int): Original LLM vocabulary size V.
            n_vocab (int): Compressed vocabulary size V'.

        Raises:
            ValueError: If dimensions are incompatible.
        """
        super().__init__()
        if d_m % n_heads != 0:
            raise ValueError('paper_d_m must be divisible by paper_n_heads.')
        self._patch_len = int(patch_len)
        self._stride = int(stride)
        self._patch_plus_two = bool(patch_plus_two)
        self._d_m = int(d_m)
        self._heads = int(n_heads)
        self._head_dim = self._d_m // self._heads

        self._patch_linear = nn.Linear(self._patch_len, self._d_m)
        self._vocab_reduce = nn.Linear(vocab_size, n_vocab, bias=False)
        self._q_proj = nn.Linear(self._d_m, self._d_m, bias=False)
        self._k_proj = nn.Linear(out_dim, self._d_m, bias=False)
        self._v_proj = nn.Linear(out_dim, self._d_m, bias=False)
        self._out_proj = nn.Linear(self._d_m, out_dim)

    def target_patch_count(self, seq_len: int) -> int:
        """
        Compute L_P from paper's formula or standard formula.

        Args:
            seq_len (int): Input time dimension length.

        Returns:
            int: Number of patches L_P (at least 1).
        """
        extra = 2 if self._patch_plus_two else 1
        n_patch = math.floor((seq_len - self._patch_len) / self._stride) + extra
        return max(1, int(n_patch))

    def forward(self, seq_in: torch.Tensor,
                base_word_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Encode input sequence into LLM-aligned patch embeddings.

        Args:
            seq_in (torch.Tensor): Channel sequences (B, C_seq, L_total).
            base_word_embeddings (torch.Tensor): Original word table (V, D).

        Returns:
            torch.Tensor: H_T tensor (B, C_seq, L_P, D).
        """
        b_sz, c_seq, l_tot = seq_in.shape
        n_patch = self.target_patch_count(l_tot)
        needed_len = (n_patch - 1) * self._stride + self._patch_len
        pad_right = max(0, needed_len - l_tot)
        x_padded = F.pad(seq_in, (0, pad_right), value=0.0)
        patches = x_padded.unfold(2, self._patch_len, self._stride)
        # unfold yields (B, C_seq, L_actual, P); trim to exact n_patch slices.
        patches = patches[:, :, :n_patch, :]
        flat = patches.reshape(b_sz * c_seq, n_patch, self._patch_len)
        i_tilde = self._patch_linear(flat)  # (B*C_seq, L_P, d_m)

        e_red = torch.matmul(self._vocab_reduce.weight, base_word_embeddings)
        # e_red: (V', D) trainable linear combination of vocabulary vectors.
        q = self._q_proj(i_tilde).view(
            b_sz * c_seq, n_patch, self._heads, self._head_dim
        ).transpose(1, 2)  # (N, H, L_P, head_dim)
        k = self._k_proj(e_red).view(1, self._heads, -1, self._head_dim).expand(
            b_sz * c_seq, self._heads, -1, self._head_dim
        )
        v = self._v_proj(e_red).view(1, self._heads, -1, self._head_dim).expand(
            b_sz * c_seq, self._heads, -1, self._head_dim
        )
        scores = torch.matmul(q, k.transpose(-1, -2))
        scores = scores / math.sqrt(self._head_dim)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, v).transpose(1, 2).reshape(
            b_sz * c_seq, n_patch, self._d_m
        )
        h_t = self._out_proj(attended)
        return h_t.view(b_sz, c_seq, n_patch, -1)

    def copy(self) -> 'PatchReprogrammer':
        """Return deep copy of PatchReprogrammer."""
        return copy.deepcopy(self)
