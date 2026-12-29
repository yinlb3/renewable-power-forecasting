# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""LLM backbone adapters and explicit non-LLM control backbone."""

import copy
from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class LLMBackbone(nn.Module, ABC):
    """
    Abstract sequence-to-sequence hidden-state backbone interface.

    Attributes:
        _freeze_mode: Parameter freezing policy name.
    """

    def __init__(self, freeze_mode: str) -> None:
        """
        Store freeze policy.

        Args:
            freeze_mode (str): 'frozen', 'none' or 'partial_top_layers'.
        """
        super().__init__()
        self._freeze_mode = str(freeze_mode)

    @property
    def freeze_mode(self) -> str:
        """Return configured freeze mode."""
        return self._freeze_mode

    @abstractmethod
    def hidden_size(self) -> int:
        """Return hidden dimension D of token sequences."""

    @abstractmethod
    def is_real_llm(self) -> bool:
        """Return True if backed by a language model architecture."""

    @abstractmethod
    def tag(self) -> str:
        """Return short model tag for metadata and result labeling."""

    @abstractmethod
    def encode_texts(self, texts: list[str],
                     device: torch.device) -> torch.Tensor:
        """
        Tokenize and embed texts into frozen word-embedding space.

        Args:
            texts (list[str]): Batch of prompt strings.
            device (torch.device): Target device.

        Returns:
            torch.Tensor: Text token embeddings (B, L_tok, D).
        """

    @abstractmethod
    def get_word_embeddings(self) -> torch.Tensor:
        """
        Return base vocabulary embedding matrix (V, D).

        Returns:
            torch.Tensor: Detached vocabulary embedding weights.
        """

    @abstractmethod
    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """
        Forward continuous token embeddings through backbone.

        Args:
            inputs_embeds (torch.Tensor): Continuous token vectors (B, L, D).

        Returns:
            torch.Tensor: Last hidden states (B, L, D).
        """

    def copy(self) -> 'LLMBackbone':
        """Return a deep copy of this backbone wrapper."""
        return copy.deepcopy(self)


class HFLLMBackbone(LLMBackbone):
    """
    Hugging Face Transformers backbone loaded lazily on instantiation.

    Imports `transformers` inside a method rather than at module top level so
    static checks, --help and non-LLM baselines work in environments where
    `transformers` is not installed. Never installs packages itself.

    Attributes:
        _model: Loaded AutoModel instance.
        _tokenizer: Loaded AutoTokenizer instance.
        _model_name: Model hub id or local directory string.
        _max_tok: Maximum tokenized prompt length.
        _partial_layers: Number of top layers unfrozen in partial mode.
    """

    def __init__(self, model_name_or_path: str, freeze_mode: str,
                 random_init: bool, local_files_only: bool,
                 trust_remote_code: bool, num_layers_override: int,
                 max_text_tokens: int, partial_unfreeze_layers: int) -> None:
        """
        Build HF backbone model and tokenizer and apply freezing rules.

        Args:
            model_name_or_path (str): HF hub identifier or local model dir.
            freeze_mode (str): 'frozen', 'none' or 'partial_top_layers'.
            random_init (bool): If True, initialize from config without
                pretrained weights (for pretraining-effect ablation).
            local_files_only (bool): Restrict HF loading to local cache.
            trust_remote_code (bool): Pass-through HF trust_remote_code flag
                (defaults to False for security).
            num_layers_override (int): If >0, truncate backbone to this many
                layers after loading/configuring.
            max_text_tokens (int): Max tokenized prompt length.
            partial_unfreeze_layers (int): Top layers to unfreeze in partial.

        Raises:
            ImportError: If transformers is missing when instantiated.
            ValueError: If freeze_mode is not supported.
        """
        super().__init__(freeze_mode)
        if freeze_mode not in ('frozen', 'none', 'partial_top_layers'):
            raise ValueError(f'Unsupported freeze_mode: {freeze_mode}')
        self._model_name = str(model_name_or_path)
        self._random_init = bool(random_init)
        self._max_tok = int(max_text_tokens)
        self._partial_layers = int(partial_unfreeze_layers)
        self._model, self._tokenizer = self._load_hf(
            model_name_or_path, random_init, local_files_only,
            trust_remote_code, num_layers_override
        )
        self._apply_freezing()

    @staticmethod
    def _load_hf(model_name: str, random_init: bool, local_only: bool,
                 trust_remote: bool, layers_override: int) -> tuple:
        """
        Deferred import of transformers and model construction.

        Deferred because transformers is a heavy optional dependency not
        installed in the default static-check environment.
        """
        try:
            from transformers import AutoConfig, AutoModel, AutoTokenizer
        except ModuleNotFoundError as exc:
            raise ImportError(
                'HFLLMBackbone requires the optional package "transformers" '
                'at experiment run time. Static checks and non-LLM controls '
                'do not require it; install transformers in a user-managed '
                'environment before running HF LLM experiments.'
            ) from exc
        hf_cfg = AutoConfig.from_pretrained(
            model_name, local_files_only=local_only,
            trust_remote_code=trust_remote,
        )
        if layers_override > 0 and hasattr(hf_cfg, 'num_hidden_layers'):
            hf_cfg.num_hidden_layers = int(layers_override)
        if random_init:
            model = AutoModel.from_config(hf_cfg)
        else:
            model = AutoModel.from_pretrained(
                model_name, config=hf_cfg,
                local_files_only=local_only,
                trust_remote_code=trust_remote,
            )
        if layers_override > 0:
            HFLLMBackbone._slice_module_layers(model, int(layers_override))
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_only,
            trust_remote_code=trust_remote,
        )
        return model, tokenizer

    @staticmethod
    def _slice_module_layers(model: nn.Module, k: int) -> None:
        """Slice common HF layer containers to first k layers."""
        locations = [
            (getattr(model, 'encoder', None), 'layer'),
            (getattr(model, 'transformer', None), 'h'),
            (model, 'h'),
            (model, 'layers'),
        ]
        for owner, attr in locations:
            if owner is None:
                continue
            container = getattr(owner, attr, None)
            is_list = isinstance(container, (nn.ModuleList, list))
            if is_list and len(container) > k:
                setattr(owner, attr, nn.ModuleList(list(container[:k])))
                break

    def _apply_freezing(self) -> None:
        """Apply requires_grad flags per freeze_mode."""
        if self._freeze_mode == 'none':
            for p in self._model.parameters():
                p.requires_grad = True
        elif self._freeze_mode == 'frozen':
            for p in self._model.parameters():
                p.requires_grad = False
            self._model.eval()
        elif self._freeze_mode == 'partial_top_layers':
            for p in self._model.parameters():
                p.requires_grad = False
            layer_lists = []
            for obj, attr in (
                (getattr(self._model, 'encoder', None), 'layer'),
                (getattr(self._model, 'transformer', None), 'h'),
                (self._model, 'h'),
                (self._model, 'layers'),
            ):
                container = getattr(obj, attr, None)
                if isinstance(container, (nn.ModuleList, list)):
                    layer_lists.append(list(container))
                    break
            flat_layers = layer_lists[0] if layer_lists else []
            k = max(1, min(self._partial_layers, len(flat_layers)))
            for layer_mod in flat_layers[-k:]:
                for p in layer_mod.parameters():
                    p.requires_grad = True

    def train(self, mode: bool = True) -> 'HFLLMBackbone':
        """
        Override train mode so fully frozen HF backbone stays in eval mode.

        Args:
            mode (bool): Desired training mode.

        Returns:
            HFLLMBackbone: Self.
        """
        super().train(mode)
        if self._freeze_mode == 'frozen':
            self._model.eval()
        return self

    def hidden_size(self) -> int:
        """Return LLM hidden size D from config."""
        cfg = self._model.config
        return int(getattr(cfg, 'hidden_size', getattr(cfg, 'n_embd', 0)) or 0)

    def is_real_llm(self) -> bool:
        """Return True since this wrapper wraps a language model."""
        return True

    def tag(self) -> str:
        """Return descriptive tag including pretraining and freeze policy."""
        state = 'random_init' if self._random_init else 'pretrained'
        return f'hf_{state}_{self._freeze_mode}'

    def encode_texts(self, texts: list[str],
                     device: torch.device) -> torch.Tensor:
        """
        Tokenize texts and embed with frozen input embedding table.

        Args:
            texts (list[str]): Batch of prompt strings.
            device (torch.device): Target device.

        Returns:
            torch.Tensor: Detached text embeddings (B, L_tok, D).
        """
        enc = self._tokenizer(
            texts, padding=True, truncation=True,
            max_length=self._max_tok, return_tensors='pt',
        )
        input_ids = enc['input_ids'].to(device)
        emb_table = self._model.get_input_embeddings()
        with torch.no_grad():
            return emb_table(input_ids).detach()

    def get_word_embeddings(self) -> torch.Tensor:
        """Return detached base vocabulary matrix (V, D)."""
        return self._model.get_input_embeddings().weight.detach()

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Forward continuous embeddings and return last_hidden_state."""
        out = self._model(inputs_embeds=inputs_embeds)
        if hasattr(out, 'last_hidden_state'):
            return out.last_hidden_state
        if isinstance(out, tuple):
            return out[0]
        raise RuntimeError('Unexpected HF model output type.')


class NonLLMTransformerBackbone(nn.Module):
    """
    Explicit non-LLM Transformer encoder control (w/o LLM ablation).

    Uses randomly initialized standard Transformer encoder layers and
    forbids text token embedding or vocabulary access so no LLM prior enters.

    Attributes:
        _encoder: nn.TransformerEncoder stack.
        _d_model: Hidden size of the non-LLM encoder.
    """

    def __init__(self, d_model: int, n_layers: int, n_heads: int,
                 dropout: float) -> None:
        """
        Initialize non-LLM Transformer encoder.

        Args:
            d_model (int): Encoder model dimension.
            n_layers (int): Number of encoder layers.
            n_heads (int): Number of attention heads.
            dropout (float): Dropout probability.
        """
        super().__init__()
        self._d_model = int(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=4 * d_model, dropout=dropout, batch_first=True,
        )
        self._encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def hidden_size(self) -> int:
        """Return non-LLM hidden dimension."""
        return self._d_model

    def is_real_llm(self) -> bool:
        """Return False marking this as a non-LLM method control."""
        return False

    def tag(self) -> str:
        """Return explicit non-LLM control tag."""
        return 'non_llm_transformer_control'

    def encode_texts(self, texts: list[str],
                     device: torch.device) -> torch.Tensor:
        """Raise RuntimeError to prevent accidental LLM/text usage."""
        raise RuntimeError('Text prompts forbidden for non-LLM control.')

    def get_word_embeddings(self) -> torch.Tensor:
        """Raise RuntimeError to prevent accidental vocab alignment usage."""
        raise RuntimeError('Word vocab unavailable for non-LLM control.')

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Forward continuous tokens through Transformer encoder."""
        return self._encoder(inputs_embeds)

    def copy(self) -> 'NonLLMTransformerBackbone':
        """Return deep copy of this non-LLM backbone."""
        return copy.deepcopy(self)
