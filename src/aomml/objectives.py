"""The LASSO objective and its analytic subgradient.

Training uses ``lasso_objective`` and lets autograd differentiate it. The other two
functions are only for checking: one is the subgradient worked out by hand, the
other tests whether a given vector is a valid subgradient.
"""

from __future__ import annotations

import torch

__all__ = ["lasso_objective", "analytic_lasso_subgradient", "is_valid_subgradient"]


def _check_shapes(w: torch.Tensor, X: torch.Tensor, y: torch.Tensor) -> None:
    """Reject shapes that would give a wrong loss without an error.

    A ``y`` of shape ``(n, 1)`` minus a prediction of shape ``(n,)`` broadcasts to
    an ``n x n`` matrix, and the loss still looks plausible.
    """
    if w.ndim != 1:
        raise ValueError(f"w must be 1-D, got shape {tuple(w.shape)}")
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {tuple(X.shape)}")
    if y.ndim != 1:
        raise ValueError(
            f"y must be 1-D, got shape {tuple(y.shape)} -- a trailing singleton "
            "dimension here broadcasts the residual into an n x n matrix"
        )
    if X.shape[1] != w.shape[0]:
        raise ValueError(f"X has {X.shape[1]} columns but w has {w.shape[0]} entries")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]} entries")


def lasso_objective(
    w: torch.Tensor,
    X: torch.Tensor,
    y: torch.Tensor,
    lam: float,
    b: torch.Tensor | None = None,
) -> torch.Tensor:
    """``f(w) = (1/2n)||Xw + b - y||^2 + lam * ||w||_1``.

    The intercept ``b`` is not penalised, so the average of ``y`` does not get
    shrunk along with the coefficients.

    ``||w||_1`` has a kink at zero. There torch uses a slope of 0, which is one of
    the allowed choices in ``[-1, 1]``.
    """
    _check_shapes(w, X, y)
    pred = X @ w if b is None else X @ w + b
    n = X.shape[0]
    residual = pred - y
    return 0.5 / n * residual.dot(residual) + lam * w.abs().sum()


def analytic_lasso_subgradient(
    w: torch.Tensor,
    X: torch.Tensor,
    y: torch.Tensor,
    lam: float,
    b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Hand-derived subgradient of :func:`lasso_objective`, for checking autograd.

    Uses ``sign(0) = 0``, the same choice torch makes.
    """
    _check_shapes(w, X, y)
    n = X.shape[0]
    residual = (X @ w if b is None else X @ w + b) - y
    grad_w = X.T @ residual / n + lam * torch.sign(w)
    grad_b = residual.sum() / n if b is not None else None
    return grad_w, grad_b


def is_valid_subgradient(
    g: torch.Tensor,
    w: torch.Tensor,
    X: torch.Tensor,
    y: torch.Tensor,
    lam: float,
    atol: float = 1e-8,
    b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Check, one coordinate at a time, that ``g`` is a valid subgradient at ``w``.

    Where ``w_i != 0`` there is only one right value. Where ``w_i == 0`` anything
    within ``lam`` of the smooth part's gradient is allowed.
    """
    n = X.shape[0]
    residual = (X @ w if b is None else X @ w + b) - y
    smooth = X.T @ residual / n
    on_zero = w == 0
    exact = smooth + lam * torch.sign(w)
    return torch.where(
        on_zero,
        (g - smooth).abs() <= lam + atol,
        (g - exact).abs() <= atol,
    )
