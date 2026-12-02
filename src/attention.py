"""Causal temporal attention. Weights describe hidden-state allocation, not causality."""
from __future__ import annotations

import math

import torch
from torch import nn


class CausalTemporalAttention(nn.Module):
    """Single-head scaled dot-product attention over (B,T,H) TCN states.

    valid_mask is boolean (B,T), True for real rows. Both invalid queries and
    keys are excluded. Fully masked rows return zeros with finite gradients.
    Returned weights are (B,query_time,key_time), before any residual path.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False)
        self.output = nn.Linear(hidden_size, hidden_size, bias=False)
        self.hidden_size = hidden_size

    def forward(self, hidden, valid_mask):
        if hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size or hidden.shape[1] == 0:
            raise ValueError("Expected nonempty (B,T,hidden_size) states")
        if valid_mask.shape != hidden.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean (B,T)")
        valid_mask = valid_mask.to(hidden.device)
        # Ignore even nonfinite sentinel values at padded positions.
        clean = hidden.masked_fill(~valid_mask[..., None], 0)
        q, k, v = self.query(clean), self.key(clean), self.value(clean)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.hidden_size)
        causal = torch.ones(hidden.shape[1], hidden.shape[1], device=hidden.device,
                            dtype=torch.bool).tril()
        allowed = causal[None] & valid_mask[:, None, :] & valid_mask[:, :, None]
        masked = logits.masked_fill(~allowed, -torch.inf)
        # softmax(-inf,...,-inf) is undefined: replace empty rows before softmax.
        masked = torch.where(allowed.any(dim=-1, keepdim=True), masked, torch.zeros_like(masked))
        weights = torch.softmax(masked, dim=-1).masked_fill(~allowed, 0)
        context = self.output(weights @ v).masked_fill(~valid_mask[..., None], 0)
        return context, weights
