"""Write Project.ipynb, without outputs, from the text and code below.

To change the notebook, edit this file and then run both commands:

    uv run python tools/build_notebook.py
    uv run jupyter nbconvert --execute --to notebook --inplace Project.ipynb
"""

import json
from pathlib import Path

C = []


def md(s):
    C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").split("\n")})


def co(s):
    C.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": s.strip("\n").split("\n"),
        }
    )


md(r"""
# Stochastic Subgradient Descent, with and without Momentum

**Course project: Advanced Optimization Methods for Machine Learning**

This notebook tests two optimisers written from scratch: stochastic subgradient descent (SSGD) and
SSGD with momentum. Both are used on problems whose objective has *kinks*, points where the slope
is not defined:

- **LASSO regression**: linear regression plus a penalty $\lambda\lVert w\rVert_1$ that pushes
  coefficients towards zero. The kink is at $w_i = 0$.
- **A ReLU neural network**: the kink is where the input to a ReLU is $0$.

We start with made-up data, where the right answer is known, and then move to real data
(California housing and MNIST).

### The two methods

At a kink there is a whole range of valid slopes. Any one of them is called a **subgradient**, and
the method simply uses it where gradient descent would use the gradient. *Stochastic* means each
step looks at a small random batch of rows, not the full dataset.

$$\text{SSGD:}\quad w_{k+1} = w_k - \alpha_k\, g_k$$

$$\text{Momentum:}\quad v_{k+1} = \beta v_k + g_k, \qquad w_{k+1} = w_k - \alpha_k v_{k+1}$$

Here $g_k$ is a subgradient on the current batch and $\alpha_k$ is the step size. We try three
schedules: $\alpha_0$ (constant), $\alpha_0/\sqrt{k+1}$ and $\alpha_0/(k+1)$.

### One thing to know first

With subgradients, a step can make the objective *worse*, even when everything works. The theory
only makes promises about the **best iterate so far** and the **average iterate**, so we track
those next to the current value.

The code is in `src/aomml/`, and its tests are in `tests/`.
""")

co(r"""
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")

import statistics

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Lasso

from aomml.data import (load_california_housing, load_mnist, make_sparse_regression,
                        train_test_split)
from aomml.models import LinearModel, ReLUMLP
from aomml.objectives import analytic_lasso_subgradient, is_valid_subgradient, lasso_objective
from aomml.optimizers import SSGD, SSGDMomentum
from aomml.train import evaluate_accuracy, train
from aomml.utils import Standardizer, get_device, seed_everything

seed_everything(42)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.figsize": (11, 4), "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})

# LASSO runs in float64 on the CPU, for a close comparison with scikit-learn.
# MNIST runs in float32, on Apple's GPU (MPS) when there is one.
print("LASSO device:", get_device(dtype=torch.float64), "| MNIST device:", get_device(dtype=torch.float32))
""")

md(r"""
---
## The objective, and a check of its subgradient

$$f(w, b) = \frac{1}{2n}\lVert Xw + b\mathbf{1} - y\rVert_2^2 + \lambda\lVert w\rVert_1$$

The intercept $b$ is not penalised. If it were, the average of $y$ would be shrunk too.

Before optimising anything, we check two things:

1. Where $f$ is smooth, autograd should agree with the formula worked out by hand:
   $\tfrac{1}{n}X^\top(Xw + b - y) + \lambda\,\mathrm{sign}(w)$.
2. At $w = 0$, any $g$ with $\lvert g_i - [\tfrac1n X^\top(Xw-y)]_i\rvert \le \lambda$ is a valid
   subgradient. PyTorch picks $\mathrm{sign}(0) = 0$, which should pass this check.
""")

co(r"""
data = make_sparse_regression(n=200, d=50, k=5, noise_std=0.1, seed=42)
lam = 0.02
print(f"synthetic problem: X {tuple(data.X.shape)}, {data.support.numel()} true non-zeros "
      f"at indices {data.support.tolist()}")

# (1) smooth point: autograd vs closed form
w = torch.randn(50, dtype=torch.float64, requires_grad=True)
b = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
g_w, g_b = torch.autograd.grad(lasso_objective(w, data.X, data.y, lam, b), [w, b])
a_w, a_b = analytic_lasso_subgradient(w.detach(), data.X, data.y, lam, b.detach())
print(f"max |autograd - analytic|  = {(g_w - a_w).abs().max():.2e}   (weights)")
print(f"    |autograd - analytic|  = {(g_b - a_b).abs():.2e}   (intercept)")

# (2) non-smooth point w = 0
w0 = torch.zeros(50, dtype=torch.float64, requires_grad=True)
g0, = torch.autograd.grad(lasso_objective(w0, data.X, data.y, lam), [w0])
valid = is_valid_subgradient(g0, w0.detach(), data.X, data.y, lam)
print(f"at w = 0: all {valid.numel()} coordinates a valid subgradient? {bool(valid.all())}")
""")

md(r"""
---
## E1: do we reach the right answer?

We run both optimisers on the same synthetic LASSO problem and compare them with scikit-learn,
which solves it with a completely different method (coordinate descent). The left plot shows the
**gap**: how far the best objective so far is above scikit-learn's optimum $f^\star$.
""")

co(r"""
loss = lambda m, Xb, yb: lasso_objective(m.weight, Xb, yb, lam, m.bias)

sk = Lasso(alpha=lam, fit_intercept=True, max_iter=200_000, tol=1e-14).fit(data.X.numpy(), data.y.numpy())
w_star = torch.tensor(sk.coef_, dtype=torch.float64)
f_star = float(lasso_objective(w_star, data.X, data.y, lam, torch.tensor(sk.intercept_)))
print(f"scikit-learn optimum  f* = {f_star:.10f}   ({int((w_star.abs() > 1e-8).sum())} non-zeros)")

runs = {}
for label, make_opt in [
    ("SSGD",           lambda p: SSGD(p, lr=0.3, schedule="inv_sqrt")),
    ("SSGD + momentum", lambda p: SSGDMomentum(p, lr=0.05, beta=0.9, schedule="inv_sqrt")),
]:
    model = LinearModel(50)
    runs[label] = (train(model, loss, data.X, data.y, make_opt(model.parameters()),
                         epochs=300, batch_size=32, eval_every=25, seed=0), model)

fig, (ax1, ax2) = plt.subplots(1, 2)
for label, (h, model) in runs.items():
    ax1.semilogy(h.step, np.array(h.f_best) - f_star, label=label, lw=1.6)
    err = (model.weight.detach() - w_star).abs().max()
    print(f"{label:<16} f_best - f* = {h.final_best - f_star:.3e}   max|w - w_sklearn| = {err:.5f}")
ax1.set(xlabel="iteration $k$", ylabel=r"$f(w_k^{best}) - f^\star$",
        title="E1: optimality gap vs scikit-learn optimum")
ax1.legend()

ax2.stem(np.arange(50), w_star.numpy(), linefmt="C7-", markerfmt="C7o", basefmt=" ", label="scikit-learn")
ax2.plot(np.arange(50), runs["SSGD"][1].weight.detach().numpy(), "C0.", ms=7, label="SSGD")
ax2.plot(data.support.numpy(), data.w_true[data.support].numpy(), "rx", ms=9, mew=2, label="true support")
ax2.set(xlabel="coefficient index", ylabel="value", title="E1: recovered coefficients")
ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
---
## E2: the objective goes up on many steps

It is easy to mistake this for a bug. Below we record the objective after every single step and
compare the current value $f(w_k)$ with the best so far and with the running average of the
iterates (the *Polyak average*).

The current value keeps bouncing up. Part of that is batch noise, because each step only sees 32
rows. Part of it is the method itself: a subgradient at a kink need not point downhill.
""")

co(r"""
model = LinearModel(50)
h = train(model, loss, data.X, data.y, SSGD(model.parameters(), lr=0.3, schedule="inv_sqrt"),
          epochs=200, batch_size=32, eval_every=1, seed=0)

rises = sum(1 for a, b in zip(h.f, h.f[1:]) if b > a)
print(f"f(w_k) increased on {rises} of {len(h.f) - 1} steps "
      f"({100 * rises / (len(h.f) - 1):.0f}%)")
print(f"gap to the optimum: {h.f[0] - f_star:.3f} at the start, {h.final_best - f_star:.1e} at best")

fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.plot(h.step, h.f, color="C3", lw=0.8, alpha=0.8, label=r"$f(w_k)$  (current)")
ax1.plot(h.step, h.f_best, color="C0", lw=2, label=r"$\min_{j\leq k} f(w_j)$  (best)")
ax1.plot(h.step, h.f_avg, color="C2", lw=1.5, ls="--", label="Polyak average")
ax1.axhline(f_star, color="k", ls=":", lw=1, label=r"$f^\star$")
ax1.set(xlabel="iteration $k$", ylabel="objective", title="E2: current, best and average iterate",
        ylim=(f_star - 0.01, np.percentile(h.f, 97)))
ax1.legend(fontsize=8)

zoom = slice(len(h.step) // 3, len(h.step) // 3 + 60)
ax2.plot(np.array(h.step)[zoom], np.array(h.f)[zoom], "C3.-", lw=1, ms=4, label=r"$f(w_k)$")
ax2.plot(np.array(h.step)[zoom], np.array(h.f_best)[zoom], "C0-", lw=2, label="best so far")
ax2.set(xlabel="iteration $k$", ylabel="objective", title="E2: zoomed in on 60 steps")
ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
---
## E3: the step size decides whether you converge

In theory, a **constant** step only gets you near $f^\star$. After that it hovers at a distance
that depends on the step size. To actually converge, the steps must shrink to zero, but slowly
enough that their sum is still infinite.

To see this, we train for 100 epochs and then for 400. A schedule that is only hovering gains
nothing from the extra time. We report the *typical gap*, the median of $f(w_k) - f^\star$ over the
second half of the run. The best value so far would be misleading here, because a longer run always
gets more lucky draws.

We do this for a small starting step ($\alpha_0 = 0.1$) and a large one ($\alpha_0 = 2.0$).
""")

co(r"""
noisy = make_sparse_regression(n=200, d=40, k=5, noise_std=0.5, seed=3)
loss_n = lambda m, Xb, yb: lasso_objective(m.weight, Xb, yb, 0.02, m.bias)
sk_n = Lasso(alpha=0.02, fit_intercept=True, max_iter=200_000, tol=1e-14).fit(noisy.X.numpy(), noisy.y.numpy())
f_star_n = float(lasso_objective(torch.tensor(sk_n.coef_), noisy.X, noisy.y, 0.02,
                                 torch.tensor(sk_n.intercept_)))

labels = {"constant": r"$\alpha_0$", "inv_sqrt": r"$\alpha_0/\sqrt{k+1}$", "inv": r"$\alpha_0/(k+1)$"}

plt.figure(figsize=(11, 4))
ax = plt.subplot(1, 2, 1)
print(f"{'alpha_0':<8} {'schedule':<10} {'typical gap, 100 ep':>20} {'typical gap, 400 ep':>20}")
print("-" * 61)
for alpha_0 in (0.1, 2.0):
    for i, sched in enumerate(labels):
        gaps = []
        for ep in (100, 400):
            m = LinearModel(40)
            hh = train(m, loss_n, noisy.X, noisy.y, SSGD(m.parameters(), lr=alpha_0, schedule=sched),
                       epochs=ep, batch_size=8, eval_every=50, seed=0, track_average=False)
            gap = statistics.median(hh.f[len(hh.f) // 2:]) - f_star_n
            gaps.append(f"{gap:.2e}" if np.isfinite(hh.f[-1]) else "blew up")
        print(f"{alpha_0:<8} {sched:<10} {gaps[0]:>20} {gaps[1]:>20}")
        if alpha_0 == 0.1:
            ax.semilogy(hh.step, np.array(hh.f) - f_star_n, lw=1.2, label=labels[sched], color=f"C{i}")
print(f"\ngap at the start (w = 0): {hh.f[0] - f_star_n:.2f}")

ax.set(xlabel="iteration $k$", ylabel=r"$f(w_k) - f^\star$", title=r"E3: gap over time, $\alpha_0 = 0.1$")
ax.legend(fontsize=8)

ax2 = plt.subplot(1, 2, 2)
ks = np.arange(1, 2000)
for i, (lbl, f) in enumerate(zip(labels.values(),
                                 [np.ones(len(ks)), 1 / np.sqrt(ks + 1), 1 / (ks + 1)])):
    ax2.loglog(ks, f, label=f"{lbl}, sum = {f.sum():.0f}", color=f"C{i}")
ax2.set(xlabel="iteration $k$", ylabel="step size (for $\\alpha_0 = 1$)", title="E3: how fast each schedule shrinks")
ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
With $\alpha_0 = 0.1$ the theory shows up clearly:

- **Constant**: hovers about 0.03 above the optimum. Four times the training changes almost nothing.
- **$\alpha_0/\sqrt{k+1}$**: keeps improving, by about 4x, and ends roughly 900x closer than the
  constant step.
- **$\alpha_0/(k+1)$**: the steps shrink so fast that the run gets stuck far from the optimum.

With $\alpha_0 = 2.0$ the constant step is simply too big, and the run blows up. The shrinking
schedules survive because their steps soon become small. This time $\alpha_0/(k+1)$ does best, since
it starts with big steps and then quiets the noise fastest.

So $\alpha_0/(k+1)$ can be the best or the worst choice depending on $\alpha_0$, while
$\alpha_0/\sqrt{k+1}$ works in both cases. That is why it is the default in this project.

---
## E4: what momentum really buys you

Momentum helps most when a problem is **ill-conditioned**: steep in some directions and nearly flat
in others. Plain steps then zig-zag across a narrow valley. To isolate this effect, E4 uses a
simpler problem than the rest of the notebook: no noise, no L1 penalty, and all 300 rows in every
step. The condition number of $X$ is 200.

There is a trap when comparing values of $\beta$. Momentum adds up past gradients, so in a steady
state its **effective step** is $\alpha_0/(1-\beta)$. With the same $\alpha_0$, $\beta = 0.99$ takes
steps 100 times larger than $\beta = 0$. So we compare twice: once with the same $\alpha_0$ (left),
and once with the same effective step (right).
""")

co(r"""
ill = make_sparse_regression(n=300, d=30, k=30, noise_std=0.0, condition_number=200.0, seed=11)
smooth_loss = lambda m, Xb, yb: lasso_objective(m.weight, Xb, yb, 0.0, m.bias)
print(f"condition number of X: {torch.linalg.cond(ill.X):.1f}")

def run_beta(beta, lr, epochs=3000):
    m = LinearModel(30)
    opt = (SSGD(m.parameters(), lr=lr, schedule="constant") if beta == 0
           else SSGDMomentum(m.parameters(), lr=lr, beta=beta, schedule="constant"))
    return train(m, smooth_loss, ill.X, ill.y, opt, epochs=epochs,
                 batch_size=300, eval_every=25, seed=0)

betas = [0.0, 0.5, 0.9, 0.99]
fig, (ax1, ax2) = plt.subplots(1, 2)
same, matched = {}, {}

print(f"\n{'beta':<6} {'same alpha_0 = 1.0':>20} {'effective step = 1.0':>22}")
print("-" * 50)
for i, beta in enumerate(betas):
    h_same = run_beta(beta, 1.0)                 # effective step = 1/(1-beta)
    h_match = run_beta(beta, 1.0 - beta if beta > 0 else 1.0)   # effective step = 1.0
    same[beta], matched[beta] = h_same.final_best, h_match.final_best
    ax1.semilogy(h_same.step, h_same.f_best, color=f"C{i}", lw=1.6, label=rf"$\beta = {beta}$")
    ax2.semilogy(h_match.step, h_match.f_best, color=f"C{i}", lw=1.6, label=rf"$\beta = {beta}$")
    print(f"{beta:<6} {h_same.final_best:>20.3e} {h_match.final_best:>22.3e}")

print(f"\nbeta = 0 vs 0.99, same alpha_0       : {same[0.0] / same[0.99]:.3g}x lower")
print(f"beta = 0 vs 0.99, same effective step : {matched[0.0] / matched[0.99]:.3g}x lower")

ax1.set(xlabel="iteration $k$", ylabel=r"$f(w_k^{best})$",
        title=r"E4: same $\alpha_0 = 1$")
ax2.set(xlabel="iteration $k$", ylabel=r"$f(w_k^{best})$",
        title=r"E4: same effective step $= 1$")
ax1.legend(); ax2.legend()
plt.tight_layout(); plt.show()
""")

md(r"""
With the same $\alpha_0$, momentum looks hundreds of millions of times better. With the same
effective step, the difference disappears. So the gain on the left comes from the larger effective
step.

Could plain SSGD just take that larger step? For a quadratic problem like this one, theory says a run
is stable only while $\alpha_0 < 2(1+\beta)/L$, where $L$ is the largest curvature. The next cell
runs each method just below and just above its own limit.
""")

co(r"""
Z = torch.cat([ill.X, torch.ones(len(ill.X), 1, dtype=torch.float64)], dim=1)   # features + intercept
L = float(torch.linalg.eigvalsh(Z.T @ Z / len(Z))[-1])

print(f"{'beta':<6} {'limit on alpha_0':>17} {'effective step':>15} {'best f at 98%':>15} {'at 102%':>10}")
print("-" * 67)
for beta in betas:
    limit = 2 * (1 + beta) / L
    below, above = run_beta(beta, 0.98 * limit), run_beta(beta, 1.02 * limit)
    outcome = "stable" if above.f[-1] < above.f[0] else "blew up"
    print(f"{beta:<6} {limit:>17.2f} {limit / (1 - beta):>15.1f} {below.final_best:>15.1e} {outcome:>10}")
""")

md(r"""
The limits are where the theory puts them. Plain SSGD blows up just above a step of 1.9. With
$\beta = 0.99$, $\alpha_0$ can go up to about 3.8, which is an effective step of about 378.

With each method at 98% of its own limit, momentum still ends tens of millions of times lower. So its
advantage on this problem is real, and it comes from staying stable at a much larger effective
step. This matches the classic result that momentum improves the dependence on the condition
number from $\kappa$ to $\sqrt{\kappa}$.

### Side note: two ways to write momentum

The **buffer** form is $v \leftarrow \beta v + g,\; w \leftarrow w - \alpha_k v$. Polyak's original
**difference** form is $w \leftarrow w - \alpha_k g + \beta(w_k - w_{k-1})$.
""")

co(r"""
plt.figure(figsize=(7, 4))
ax = plt.gca()
for sched, ls in [("constant", "-"), ("inv_sqrt", "--")]:
    for variant, c in [("buffer", "C0"), ("difference", "C3")]:
        m = LinearModel(30)
        hh = train(m, smooth_loss, ill.X, ill.y,
                   SSGDMomentum(m.parameters(), lr=1.0, beta=0.9, schedule=sched, variant=variant),
                   epochs=1500, batch_size=300, eval_every=25, seed=0)
        ax.semilogy(hh.step, hh.f_best, ls, color=c, lw=1.5, label=f"{variant}, {sched}")
ax.set(xlabel="iteration $k$", ylabel=r"$f(w_k^{best})$", title="Buffer and difference form")
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
With a constant step the two forms are the same method, so the solid curves lie on top of each other.
With a shrinking step they differ (dashed curves). The buffer form rescales all past gradients by
the current $\alpha_k$, while the difference form keeps the last move at its original size.

---
## E5: how sparse is the solution?

A larger $\lambda$ pushes more coefficients towards zero. scikit-learn sets them to *exactly* zero.
Subgradient descent does not: each step pushes a coefficient towards zero and then overshoots. So we
count a coefficient as "found" when its size is above a cut-off of 0.01.
""")

co(r"""
lams = np.logspace(-3, -0.3, 10)
nnz_ours, nnz_sk, found_all, found_exactly, exact_zeros = [], [], [], [], []
for lm in lams:
    m = LinearModel(50)
    train(m, lambda mm, Xb, yb: lasso_objective(mm.weight, Xb, yb, float(lm), mm.bias),
          data.X, data.y, SSGD(m.parameters(), lr=0.3, schedule="inv_sqrt"),
          epochs=200, batch_size=32, eval_every=200, seed=0)
    w_hat = m.weight.detach()
    nnz_ours.append(int((w_hat.abs() > 1e-2).sum()))
    exact_zeros.append(int((w_hat == 0).sum()))
    sk_i = Lasso(alpha=float(lm), fit_intercept=True, max_iter=100_000, tol=1e-12).fit(data.X.numpy(), data.y.numpy())
    nnz_sk.append(int((np.abs(sk_i.coef_) > 1e-8).sum()))
    recovered = set(torch.nonzero(w_hat.abs() > 1e-2).flatten().tolist())
    truth = set(data.support.tolist())
    found_all.append(truth <= recovered)
    found_exactly.append(truth == recovered)

print("coefficients found at each lambda:", nnz_ours)
print(f"all five true features found at {sum(found_all)} of {len(lams)} lambdas, "
      f"and exactly those five at {sum(found_exactly)}")
print(f"most coefficients set to exactly zero: SSGD {max(exact_zeros)} of 50, "
      f"scikit-learn {50 - min(nnz_sk)} of 50")

fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.semilogx(lams, nnz_ours, "C0o-", label="SSGD (threshold $10^{-2}$)")
ax1.semilogx(lams, nnz_sk, "C7s--", label="scikit-learn (exact zeros)")
ax1.axhline(data.support.numel(), color="r", ls=":", label=f"true = {data.support.numel()}")
ax1.set(xlabel=r"$\lambda$", ylabel="non-zero coefficients", title="E5: how many coefficients are kept")
ax1.legend(fontsize=8)

m = LinearModel(50)
train(m, loss, data.X, data.y, SSGD(m.parameters(), lr=0.3, schedule="inv_sqrt"),
      epochs=300, batch_size=32, eval_every=300, seed=0)
mag = np.sort(m.weight.detach().abs().numpy())[::-1]
ax2.semilogy(mag, "C0.-", ms=5)
ax2.axvline(data.support.numel() - 0.5, color="r", ls=":", label="true support size")
ax2.axhline(1e-2, color="k", ls="--", lw=1, label="threshold")
ax2.set(xlabel="coefficient rank", ylabel="|w| (sorted)", title="E5: coefficient magnitudes")
ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
Only five features truly matter here. We find all five at every $\lambda$, but at the smallest values
of $\lambda$ some extra ones pass the cut-off as well.

The right plot shows why a cut-off works. At $\lambda = 0.02$ there is a wide gap between the five
real coefficients and the rest, which sit close to zero without reaching it.

---
## E6: real data needs scaling first

Next is California housing: predict house values from eight features. The repo includes a copy of
the data, so this needs no download. The features have very different scales, so we run the same
optimiser on the raw features and on *standardised* ones (mean 0, standard deviation 1).
""")

co(r"""
Xc, yc, names = load_california_housing(n_samples=4000)
# The rows are stored by location, so the split has to be shuffled.
Xtr_raw, Xte_raw, ytr, yte = train_test_split(Xc, yc, test_size=0.2, seed=42)
print(f"split: {len(Xtr_raw)} train / {len(Xte_raw)} test   "
      f"(mean latitude {Xtr_raw[:, 6].mean():.2f} vs {Xte_raw[:, 6].mean():.2f})")

print("feature standard deviations (raw):")
for nm, s in zip(names, Xtr_raw.std(0)):
    print(f"   {nm:<12} {s:10.3f}")
print(f"\nthe largest is {Xtr_raw.std(0).max() / Xtr_raw.std(0).min():.0f}x the smallest\n")

scaler = Standardizer().fit(Xtr_raw)          # fitted on the training rows only
Xtr_std, Xte_std = scaler.transform(Xtr_raw), scaler.transform(Xte_raw)

lam_c = 0.01
loss_c = lambda m, Xb, yb: lasso_objective(m.weight, Xb, yb, lam_c, m.bias)
for label, (A, B) in [("raw features", (Xtr_raw, Xte_raw)), ("standardised", (Xtr_std, Xte_std))]:
    m = LinearModel(8)
    hh = train(m, loss_c, A, ytr, SSGD(m.parameters(), lr=0.2, schedule="inv_sqrt"),
               epochs=300, batch_size=64, eval_every=100, seed=0, track_average=False)
    with torch.no_grad():
        rmse = float(((m(B) - yte) ** 2).mean().sqrt())
    print(f"{label:<14} final objective = {hh.f[-1]:>7.4f}   test RMSE = {rmse:>7.4f}")

sk_c = Lasso(alpha=lam_c, fit_intercept=True, max_iter=100_000).fit(Xtr_std.numpy(), ytr.numpy())
f_star_c = float(lasso_objective(torch.tensor(sk_c.coef_), Xtr_std, ytr, lam_c, torch.tensor(sk_c.intercept_)))
rmse = np.sqrt(((sk_c.predict(Xte_std.numpy()) - yte.numpy()) ** 2).mean())
print(f"{'scikit-learn':<14} final objective = {f_star_c:>7.4f}   test RMSE = {rmse:>7.4f}")
""")

md(r"""
On the raw features the run blows up to **NaN**. The largest feature produces gradients thousands of
times bigger than the smallest one, so no single step size suits both. On standardised features the
same optimiser gets almost the same test error as scikit-learn.

---
## E7: a ReLU network on MNIST

Finally, a small neural network ($784 \to 128 \to 10$) that recognises handwritten digits. After the
lesson from E4 we give both optimisers the same effective step: $1.0$ for SSGD, and
$0.1/(1-0.9) = 1.0$ for momentum.
""")

co(r"""
device = get_device(dtype=torch.float32)
mnist = load_mnist()

# Validation accuracy decides which optimiser we pick. Test accuracy is shown for both.
X_all, y_all = mnist["X_train"].to(device), mnist["y_train"].to(device)
Xtr_m, Xval_m, ytr_m, yval_m = train_test_split(X_all, y_all, test_size=0.1, seed=42)
Xte_m, yte_m = mnist["X_test"].to(device), mnist["y_test"].to(device)
print(f"MNIST on {device}: {len(Xtr_m)} train / {len(Xval_m)} val / {len(Xte_m)} test")
print(f"pixels in [{Xtr_m.min():.0f}, {Xtr_m.max():.0f}], labels {ytr_m.dtype}")

ce = lambda m, A, B: torch.nn.functional.cross_entropy(m(A), B)
probe = lambda mm: ce(mm, Xtr_m[:10_000], ytr_m[:10_000])

plt.figure(figsize=(11, 4))
ax = plt.subplot(1, 2, 1)
results, nets = {}, {}
for i, (label, make_opt) in enumerate([
    ("SSGD",            lambda p: SSGD(p, lr=1.0, schedule="inv_sqrt")),
    ("SSGD + momentum", lambda p: SSGDMomentum(p, lr=0.1, beta=0.9, schedule="inv_sqrt")),
]):
    seed_everything(0)
    net = ReLUMLP((784, 128, 10)).to(device)
    hh = train(net, ce, Xtr_m, ytr_m, make_opt(net.parameters()), epochs=5, batch_size=128,
               full_objective=probe, eval_every=100, seed=0)
    results[label] = (evaluate_accuracy(net, Xtr_m, ytr_m),
                      evaluate_accuracy(net, Xval_m, yval_m),
                      evaluate_accuracy(net, Xte_m, yte_m))
    nets[label] = net
    ax.plot(hh.step, hh.f, color=f"C{i}", alpha=0.35, lw=0.7)
    ax.plot(hh.step, hh.f_best, color=f"C{i}", lw=1.8, label=label)
ax.set(xlabel="iteration $k$", ylabel="cross-entropy", title="E7: training loss (faint = current, bold = best so far)")
ax.legend()

ax2 = plt.subplot(1, 2, 2)
labels = list(results)
x = np.arange(len(labels))
for j, (split, off) in enumerate([("train", -0.25), ("val", 0.0), ("test", 0.25)]):
    ax2.bar(x + off, [results[l][j] for l in labels], 0.24, label=split)
ax2.set(xticks=x, ylim=(0.85, 1.0), ylabel="accuracy", title="E7: MNIST accuracy after 5 epochs")
ax2.set_xticklabels(labels, fontsize=8)
ax2.legend(fontsize=8)

print(f"\n{'optimiser':<16} {'train':>8} {'val':>8} {'test':>8}")
print("-" * 42)
for l in labels:
    print(f"{l:<16} {results[l][0]:>8.4f} {results[l][1]:>8.4f} {results[l][2]:>8.4f}")
best = max(labels, key=lambda l: results[l][1])
print(f"\npicked on validation accuracy: {best}  "
      f"(val {results[best][1]:.4f} -> test {results[best][2]:.4f})")
plt.tight_layout(); plt.show()
""")

md(r"""
With the effective steps matched, the two optimisers end up about level. This is one run with one
random seed, so do not read much into the small difference.

---
## What we learned

1. **The implementation gives the right answers.** Autograd agrees with the hand-derived subgradient,
   and on LASSO both optimisers land very close to scikit-learn's solution.
2. **A rising objective is normal.** In E2 it went up on about a third of the steps, and the run still
   converged. Track the best or average iterate, not just the current one.
3. **Shrink the step size.** A constant step hovers near the optimum, or blows up if it is too large.
   $\alpha_0/\sqrt{k+1}$ was the most reliable schedule.
4. **Momentum helps because it allows larger effective steps.** At the same effective step it made no
   real difference, in E4 or on MNIST.
5. **Subgradient descent does not give exact zeros.** If you need them, use a proximal method such as
   ISTA or FISTA. That would be a natural next step for this project.

To run everything again:

```
uv sync --group dev
uv run pytest
uv run jupyter nbconvert --execute --to notebook --inplace Project.ipynb
```
""")

nb = {
    "cells": C,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "name": "python",
            "version": "3.12.14",
            "mimetype": "text/x-python",
            "file_extension": ".py",
            "pygments_lexer": "ipython3",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "nbconvert_exporter": "python",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i}"
    c["source"] = [line + "\n" for line in c["source"][:-1]] + [c["source"][-1]]

with open(Path(__file__).resolve().parents[1] / "Project.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print(f"wrote Project.ipynb: {len(C)} cells ({sum(1 for c in C if c['cell_type'] == 'code')} code)")
