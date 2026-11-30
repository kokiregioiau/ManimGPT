"""Token-level sparse dispatch of independently trained low-rank deltas (synthetic PyTorch reference).

Routing computes ``s = W_router h`` per token and selects the Top-K experts. The selected deltas are weighted and added
to the shared hidden state: ``h' = h + sum_{e in TopK} w_e * B_e A_e h * (alpha / rank)``.

Weighting convention: ``p = softmax(s)`` over all experts, and the selected weights are ``w_e = p_e / stopgrad(sum of
selected p)``. The forward weights therefore sum to one (Top-1 uses exactly one, matching how each expert was trained
alone). The detached denominator keeps a differentiable router signal: for Top-1, ``w_e = p_e / stopgrad(p_e)``, so the
backward pass sends ``grad(log p_e)`` scaled by the selected expert's contribution to the task loss.
"""

import torch
from torch import nn
from torch.nn import functional as F


class LowRankDelta(nn.Module):
    def __init__(self, width: int, rank: int, alpha: int, dropout: float):
        super().__init__()
        self.a = nn.Linear(width, rank, bias=False)
        self.b = nn.Linear(rank, width, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        nn.init.zeros_(self.b.weight)

    def forward(self, hidden):
        return self.b(self.a(self.dropout(hidden))) * self.scale


def topk_routes(scores: torch.Tensor, k: int):
    """Return selected expert indices, forward-renormalized weights, and the full router probabilities."""
    if not 1 <= k <= scores.shape[-1]:
        raise ValueError("Top-K must select between one expert and all experts")
    probabilities = scores.softmax(dim=-1)
    selected, indices = probabilities.topk(k, dim=-1)
    weights = selected / selected.sum(dim=-1, keepdim=True).detach()
    return indices, weights, probabilities


def dispatch(hidden: torch.Tensor, experts, indices: torch.Tensor, weights: torch.Tensor, trace: dict | None = None):
    """Add weighted deltas for the selected token/expert pairs only.

    Tokens are grouped per expert with index selection and the results are scattered back with ``index_add``. An expert
    with no selected token is never called. ``trace`` (optional) records calls and rows per expert.
    """
    update = torch.zeros_like(hidden)
    for index, expert in enumerate(experts):
        tokens, slots = (indices == index).nonzero(as_tuple=True)
        if trace is not None:
            entry = trace.setdefault(index, {"calls": 0, "rows": 0})
        if not tokens.numel():
            continue
        delta = expert(hidden.index_select(0, tokens)) * weights[tokens, slots].unsqueeze(-1)
        update = update.index_add(0, tokens, delta)
        if trace is not None:
            entry["calls"] += 1
            entry["rows"] += int(tokens.numel())
    return hidden + update


def dense_masked_reference(hidden: torch.Tensor, experts, indices: torch.Tensor, weights: torch.Tensor):
    """Run every expert on every token and zero the unselected contributions with a dense mask."""
    mask = torch.zeros(hidden.shape[0], len(experts), dtype=hidden.dtype).scatter(1, indices, weights)
    return hidden + sum(expert(hidden) * mask[:, index:index + 1] for index, expert in enumerate(experts))


def load_balance(probabilities: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Switch-style auxiliary loss ``E * sum_e f_e * P_e``; it equals one under uniform use."""
    count = probabilities.shape[-1]
    usage = F.one_hot(indices, count).float().mean(dim=(0, 1))
    return count * (usage * probabilities.mean(dim=0)).sum()
