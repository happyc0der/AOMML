"""The math: does the objective compute what it claims to compute?"""

import pytest
import torch

from aomml.objectives import (
    analytic_lasso_subgradient,
    is_valid_subgradient,
    lasso_objective,
)


def test_autograd_matches_analytic_subgradient(synth, lam):
    """Autograd's subgradient must equal the closed form at a smooth point."""
    w = torch.randn(synth.X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)

    f = lasso_objective(w, synth.X, synth.y, lam, b)
    g_w, g_b = torch.autograd.grad(f, [w, b])
    a_w, a_b = analytic_lasso_subgradient(w.detach(), synth.X, synth.y, lam, b.detach())

    assert torch.allclose(g_w, a_w, atol=1e-12)
    assert torch.allclose(g_b, a_b, atol=1e-12)


def test_l1_subgradient_valid_at_zero(synth, lam):
    """At w = 0 the objective is non-smooth; autograd must still return a
    *valid* element of the subdifferential, i.e. within lam of the smooth part."""
    w = torch.zeros(synth.X.shape[1], dtype=torch.float64, requires_grad=True)
    f = lasso_objective(w, synth.X, synth.y, lam)
    (g,) = torch.autograd.grad(f, [w])

    assert is_valid_subgradient(g, w.detach(), synth.X, synth.y, lam).all()


def test_subgradient_check_accounts_for_the_intercept(synth, lam):
    w = torch.randn(synth.X.shape[1], dtype=torch.float64)
    w[:3] = 0.0
    b = torch.tensor(5.0, dtype=torch.float64)
    g, _ = analytic_lasso_subgradient(w, synth.X, synth.y, lam, b)

    assert is_valid_subgradient(g, w, synth.X, synth.y, lam, b=b).all()
    assert not is_valid_subgradient(g + 2 * lam, w, synth.X, synth.y, lam, b=b).any()


def test_objective_value_matches_definition(synth, lam):
    w = torch.randn(synth.X.shape[1], dtype=torch.float64)
    n = synth.X.shape[0]
    expected = 0.5 / n * ((synth.X @ w - synth.y) ** 2).sum() + lam * w.abs().sum()
    assert torch.isclose(lasso_objective(w, synth.X, synth.y, lam), expected, atol=1e-12)


def test_intercept_is_not_penalised(synth, lam):
    """A large intercept must change only the squared error, never the L1 term."""
    w = torch.randn(synth.X.shape[1], dtype=torch.float64)
    b = torch.tensor(5.0, dtype=torch.float64)
    n = synth.X.shape[0]
    expected = 0.5 / n * ((synth.X @ w + b - synth.y) ** 2).sum() + lam * w.abs().sum()
    assert torch.isclose(lasso_objective(w, synth.X, synth.y, lam, b), expected, atol=1e-12)


@pytest.mark.parametrize(
    "bad",
    ["y_2d", "w_2d", "mismatched_features", "mismatched_rows"],
)
def test_shape_guards_reject_silent_broadcasting(synth, lam, bad):
    """An (n, 1) target would broadcast to an n x n matrix, so it must raise."""
    w, X, y = torch.zeros(50, dtype=torch.float64), synth.X, synth.y
    if bad == "y_2d":
        y = y.unsqueeze(1)
    elif bad == "w_2d":
        w = w.unsqueeze(1)
    elif bad == "mismatched_features":
        w = torch.zeros(49, dtype=torch.float64)
    else:
        y = y[:-1]

    with pytest.raises(ValueError):
        lasso_objective(w, X, y, lam)
