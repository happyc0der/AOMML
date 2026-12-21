"""Do the optimisers solve the problem?

Two references give the right answer: scikit-learn's LASSO solver, and the true
coefficients behind the synthetic data.
"""

import math
import statistics

import pytest
import torch
from conftest import sklearn_reference

from aomml.data import make_sparse_regression
from aomml.models import LinearModel, ReLUMLP
from aomml.objectives import lasso_objective
from aomml.optimizers import SSGD, SSGDMomentum
from aomml.train import train


def test_lasso_matches_sklearn(synth, lam, lasso_loss):
    """SSGD must reach the same optimum scikit-learn finds."""
    w_sk, _, f_star = sklearn_reference(synth, lam)

    model = LinearModel(synth.X.shape[1])
    history = train(
        model,
        lasso_loss,
        synth.X,
        synth.y,
        SSGD(model.parameters(), lr=0.3, schedule="inv_sqrt"),
        epochs=300,
        batch_size=32,
        eval_every=50,
        seed=0,
    )

    assert history.final_best - f_star < 1e-3
    assert (model.weight.detach() - w_sk).abs().max() < 1e-2


def test_momentum_matches_sklearn(synth, lam, lasso_loss):
    w_sk, _, f_star = sklearn_reference(synth, lam)

    model = LinearModel(synth.X.shape[1])
    history = train(
        model,
        lasso_loss,
        synth.X,
        synth.y,
        SSGDMomentum(model.parameters(), lr=0.05, beta=0.9, schedule="inv_sqrt"),
        epochs=300,
        batch_size=32,
        eval_every=50,
        seed=0,
    )

    assert history.final_best - f_star < 1e-3
    assert (model.weight.detach() - w_sk).abs().max() < 1e-2


def test_support_recovery(synth, lam, lasso_loss):
    """Every truly non-zero coefficient must be found.

    Subgradient descent does not set coefficients to exactly zero, so we use a
    cut-off, and a few extra coefficients may pass it.
    """
    model = LinearModel(synth.X.shape[1])
    train(
        model,
        lasso_loss,
        synth.X,
        synth.y,
        SSGD(model.parameters(), lr=0.3, schedule="inv_sqrt"),
        epochs=300,
        batch_size=32,
        eval_every=100,
        seed=0,
    )

    recovered = set(torch.nonzero(model.weight.detach().abs() > 1e-2).flatten().tolist())
    truth = set(synth.support.tolist())

    assert truth <= recovered, f"missed true coefficients: {truth - recovered}"
    assert len(recovered) <= len(truth) + 3


def test_diminishing_step_beats_constant_step():
    """A constant step only reaches a neighbourhood of the optimum.

    Four times the training must leave the constant-step run hovering at the same
    distance, while the 1/sqrt(k) run keeps getting closer. We compare the median
    gap over the second half of each run: the best iterate would keep creeping down
    just because a longer run gets more lucky draws.
    """
    data = make_sparse_regression(n=200, d=40, k=5, noise_std=0.5, seed=3)
    lam = 0.02
    loss = lambda m, Xb, yb: lasso_objective(m.weight, Xb, yb, lam, m.bias)  # noqa: E731
    _, _, f_star = sklearn_reference(data, lam)

    def typical_gap(schedule, epochs):
        model = LinearModel(40)
        h = train(
            model,
            loss,
            data.X,
            data.y,
            SSGD(model.parameters(), lr=0.1, schedule=schedule),
            epochs=epochs,
            batch_size=8,
            eval_every=50,
            seed=0,
        )
        gap = statistics.median(h.f[len(h.f) // 2 :]) - f_star
        # A run that blew up would also "stop improving", so rule that out first.
        assert math.isfinite(h.f[-1]), "diverged"
        assert gap < (h.f[0] - f_star) / 10, "never got close to the optimum"
        return gap

    const_short, const_long = typical_gap("constant", 100), typical_gap("constant", 400)
    decay_short, decay_long = typical_gap("inv_sqrt", 100), typical_gap("inv_sqrt", 400)

    assert const_long == pytest.approx(const_short, rel=0.25)
    assert decay_long < decay_short / 2
    assert decay_long < const_long / 100


def _ill_conditioned_run(beta, lr, epochs=3000):
    """Full-batch run on a smooth, badly-conditioned least-squares problem."""
    data = make_sparse_regression(n=300, d=30, k=30, noise_std=0.0, condition_number=200.0, seed=11)
    loss = lambda m, Xb, yb: lasso_objective(m.weight, Xb, yb, 0.0, m.bias)  # noqa: E731
    model = LinearModel(30)
    opt = (
        SSGD(model.parameters(), lr=lr, schedule="constant")
        if beta == 0
        else SSGDMomentum(model.parameters(), lr=lr, beta=beta, schedule="constant")
    )
    return train(
        model,
        loss,
        data.X,
        data.y,
        opt,
        epochs=epochs,
        batch_size=300,
        eval_every=50,
        seed=0,
    )


def test_momentum_wins_at_fixed_learning_rate():
    """At a fixed alpha_0, higher beta reaches a far lower objective.

    The effective step is alpha_0/(1-beta), so beta=0.99 takes steps 100x larger
    here. The next two tests separate that from the momentum itself.
    """
    plain = _ill_conditioned_run(0.0, 1.0).final_best
    mom = _ill_conditioned_run(0.99, 1.0).final_best
    assert mom < plain / 1e6


def test_momentum_advantage_vanishes_at_matched_effective_step():
    """With alpha_0 = 1 - beta the effective steps match, and so do the results."""
    plain = _ill_conditioned_run(0.0, 1.0).final_best
    mom = _ill_conditioned_run(0.99, 0.01).final_best
    assert 0.5 < mom / plain < 2.0, (
        f"expected comparable results at matched step, got {plain:.3e} vs {mom:.3e}"
    )


def test_momentum_is_stable_where_plain_ssgd_diverges():
    """Momentum still converges at a step where plain SSGD blows up.

    On this problem plain SSGD is stable up to a step of about 1.9.
    """
    data = make_sparse_regression(n=300, d=30, k=30, noise_std=0.0, condition_number=200.0, seed=11)
    loss = lambda m, Xb, yb: lasso_objective(m.weight, Xb, yb, 0.0, m.bias)  # noqa: E731
    with torch.no_grad():
        f_at_zero = float(loss(LinearModel(30), data.X, data.y))

    aggressive = 2.0
    plain = _ill_conditioned_run(0.0, aggressive, epochs=300).final_best
    mom = _ill_conditioned_run(0.9, aggressive, epochs=300).final_best

    assert plain >= f_at_zero, "premise: plain SSGD should fail to improve at this step"
    assert mom < f_at_zero / 100, "momentum should remain stable and converge"


def test_objective_is_not_monotone(synth, lam, lasso_loss):
    """f(w_k) goes up on some steps, while the best value so far never does."""
    model = LinearModel(synth.X.shape[1])
    h = train(
        model,
        lasso_loss,
        synth.X,
        synth.y,
        SSGD(model.parameters(), lr=0.3, schedule="inv_sqrt"),
        epochs=200,
        batch_size=32,
        eval_every=25,
        seed=0,
    )

    increases = sum(1 for a, b in zip(h.f, h.f[1:], strict=False) if b > a)
    assert increases > 0
    assert all(b <= a for a, b in zip(h.f_best, h.f_best[1:], strict=False))


def test_mlp_overfits_small_batch():
    """A network that cannot memorise 32 examples is mis-wired."""
    torch.manual_seed(0)
    X = torch.randn(32, 20)
    y = torch.randint(0, 5, (32,))
    model = ReLUMLP((20, 64, 5), dtype=torch.float32)
    loss = lambda m, Xb, yb: torch.nn.functional.cross_entropy(m(Xb), yb)  # noqa: E731

    h = train(
        model,
        loss,
        X,
        y,
        SSGDMomentum(model.parameters(), lr=0.1, beta=0.9, schedule="constant"),
        epochs=600,
        batch_size=32,
        eval_every=50,
        seed=0,
    )
    assert h.final_best < 0.05
