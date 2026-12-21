"""Stochastic subgradient descent, with and without momentum.

Both are ordinary ``torch.optim.Optimizer`` subclasses, so you can use them in any
torch training loop.

The step-size schedule matters a lot on non-smooth problems. A constant step only
gets near the optimum and then hovers there. To converge, the steps must shrink to
zero, but slowly enough that their sum is still infinite. The default,
``alpha_0 / sqrt(k+1)``, does that and has the standard ``O(1/sqrt(k))`` rate.
"""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

__all__ = ["SSGD", "SSGDMomentum", "schedule_factor", "SCHEDULES"]

SCHEDULES = ("constant", "inv_sqrt", "inv")


def schedule_factor(schedule: str, k: int) -> float:
    """Multiplier applied to the base step size at iteration ``k`` (0-indexed)."""
    if schedule == "constant":
        return 1.0
    if schedule == "inv_sqrt":
        return 1.0 / math.sqrt(k + 1)
    if schedule == "inv":
        return 1.0 / (k + 1)
    raise ValueError(f"unknown schedule {schedule!r}, expected one of {SCHEDULES}")


class _ScheduledOptimizer(Optimizer):
    """Shared step-size bookkeeping for the two methods below."""

    def _validate(self, lr: float, schedule: str) -> None:
        if lr <= 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if schedule not in SCHEDULES:
            raise ValueError(f"unknown schedule {schedule!r}, expected one of {SCHEDULES}")

    def current_lr(self, group_index: int = 0) -> float:
        """The step size that the *next* call to ``step`` will apply."""
        group = self.param_groups[group_index]
        return group["lr"] * schedule_factor(group["schedule"], group["k"])


class SSGD(_ScheduledOptimizer):
    """Stochastic subgradient descent: ``w <- w - alpha_k * g_k``.

    ``g_k`` is a subgradient at ``w_k``. Where the objective is smooth, that is the
    gradient. At a kink (``w_i = 0`` in LASSO, or a ReLU input of 0) it is the slope
    autograd picks from the allowed range.

    ``f(w_k)`` can go up from one step to the next, and that is normal. The theory is
    about the best iterate so far or the average iterate, so
    :class:`aomml.train.History` records those too.
    """

    def __init__(self, params, lr: float = 1e-2, schedule: str = "inv_sqrt") -> None:
        self._validate(lr, schedule)
        super().__init__(params, dict(lr=lr, schedule=schedule, k=0))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            alpha = group["lr"] * schedule_factor(group["schedule"], group["k"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.add_(p.grad, alpha=-alpha)
            group["k"] += 1
        return loss


class SSGDMomentum(_ScheduledOptimizer):
    """Stochastic subgradient descent with heavy-ball momentum.

    There are two ways to write it:

    ``variant="buffer"`` (default), the form torch itself uses::

        v_{k+1} = beta * v_k + g_k
        w_{k+1} = w_k - alpha_k * v_{k+1}

    ``variant="difference"``, Polyak's original heavy-ball::

        w_{k+1} = w_k - alpha_k * g_k + beta * (w_k - w_{k-1})

    With a constant step the two are identical, because
    ``w_k - w_{k-1} = -alpha * v_k``. With a shrinking step they differ: the buffer
    form rescales all past gradients by the current ``alpha_k``, while the
    difference form keeps the last move at its original size. The notebook plots
    both right after E4.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-2,
        beta: float = 0.9,
        schedule: str = "inv_sqrt",
        nesterov: bool = False,
        variant: str = "buffer",
    ) -> None:
        self._validate(lr, schedule)
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        if variant not in {"buffer", "difference"}:
            raise ValueError(f"unknown variant {variant!r}")
        if nesterov and variant != "buffer":
            raise ValueError("nesterov is only defined for the buffer variant")
        super().__init__(
            params,
            dict(lr=lr, beta=beta, schedule=schedule, k=0, nesterov=nesterov, variant=variant),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            alpha = group["lr"] * schedule_factor(group["schedule"], group["k"])
            beta, variant, nesterov = group["beta"], group["variant"], group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                if variant == "buffer":
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    # Nesterov looks one momentum step ahead of the current buffer.
                    direction = g.add(buf, alpha=beta) if nesterov else buf
                    p.add_(direction, alpha=-alpha)
                else:  # difference form
                    if "prev" not in state:
                        state["prev"] = p.detach().clone()
                    displacement = p.detach() - state["prev"]
                    state["prev"] = p.detach().clone()
                    p.add_(g, alpha=-alpha).add_(displacement, alpha=beta)

            group["k"] += 1
        return loss
