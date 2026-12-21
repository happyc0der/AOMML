# AOMML: Stochastic Subgradient Descent, with and without Momentum

This project builds two optimisers from scratch in PyTorch: stochastic subgradient descent (SSGD) and
SSGD with momentum. It tests them on LASSO regression and on a small neural network, first with made-up
data where the right answer is known, then with real data. It was the course project for Advanced
Optimization Methods for Machine Learning.

![Left: the gap to the best possible objective shrinks for both optimisers. Right: SSGD's coefficients line up with scikit-learn's.](docs/lasso.png)

*Both optimisers close in on the solution scikit-learn finds, and SSGD's coefficients match it.*

## Quick start

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The data is in the repo, and everything runs on
a normal CPU.

```bash
uv sync --group dev                  # install everything (about 1.3 GB on Linux)
uv run pytest                        # run the tests
uv run jupyter lab Project.ipynb     # open the experiments
```

The notebook already has its results saved, so you can also just read it on GitHub.

Prefer pip? On Linux, install the small CPU build of PyTorch first. The default one adds several GB of GPU
libraries that this project never uses.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu    # Linux only
pip install -r requirements-dev.txt
pip install -e .
pytest
```

## What's inside

- `Project.ipynb`: seven short experiments, E1 to E7, with plots and explanations. **Start here.**
- `src/aomml/`: the code. The optimisers are in `optimizers.py`, the LASSO objective in `objectives.py` and
  the training loop in `train.py`. The other files hold the models, data loading and small helpers.
- `tests/`: checks for the maths, the update rules, the data loading and the results.
- `tools/build_notebook.py`: writes `Project.ipynb`.
- `data/`: MNIST and a copy of the California housing data.

## How it works

Ordinary gradient descent needs a slope at every point. Some useful functions have kinks where the slope
isn't defined, like `|x|` at zero. LASSO's penalty and the ReLU units in a neural network both have
them.

A **subgradient** is any slope that is valid at a kink. Subgradient descent uses one of those and otherwise
works like gradient descent. *Stochastic* means each step looks at a small random batch of data.
**Momentum** also carries over part of the previous steps, a bit like a ball rolling downhill.

You can use both optimisers like any other PyTorch optimiser:

```python
from aomml.optimizers import SSGD, SSGDMomentum

optimizer = SSGD(model.parameters(), lr=0.3)
optimizer = SSGDMomentum(model.parameters(), lr=0.05, beta=0.9)
```

By default the step size shrinks as `lr / sqrt(k + 1)`, where `k` counts the steps.

To change the notebook, edit `tools/build_notebook.py`, then rebuild and run it:

```bash
uv run python tools/build_notebook.py
uv run jupyter nbconvert --execute --to notebook --inplace Project.ipynb
```

## Results

All of these come from the saved output in `Project.ipynb`.

- **The answers are right (E1).** On LASSO, both optimisers get within 0.0001 of scikit-learn's best
  objective, and every coefficient is within 0.0015.
- **The objective often goes up, and that's fine (E2).** It rose on 36% of the steps in a run that still
  converged. With subgradients, you track the best or average result, not just the latest one.
- **The step size has to shrink (E3).** With a constant step, the run hovered about 0.03 above the optimum,
  and four times more training barely helped. With `lr / sqrt(k + 1)` it ended about 900 times closer.
- **Momentum helps by allowing bigger steps (E4).** Momentum multiplies the real step size. Once you correct
  for that, it is no better than plain SSGD on our test problem. But it stays stable at much larger steps, and
  there it wins by a factor of tens of millions.
- **Scaling matters on real data (E6).** On raw California housing features the training blew up. On scaled
  features SSGD got a test error (RMSE) of 0.666, against 0.665 for scikit-learn.
- **It trains a neural network too (E7).** After 5 passes over MNIST, the network reads 92.9% of the test digits
  correctly with SSGD and 92.7% with momentum. That is too close to call from a single run.

## Known limits

- SSGD brings unneeded LASSO coefficients close to zero but never exactly to zero, so you need a cut-off to
  pick the important ones (E5). Proximal methods such as ISTA and FISTA avoid this.
- E4 uses a simplified problem: no noise, no penalty and all the data in every step. It shows what
  momentum does there, not on every problem.
- The MNIST results come from one random seed and short training.
- The first version used Boston housing. scikit-learn removed that dataset because one of its features is
  built on a racist assumption, so this version uses California housing instead.

## Credits

Built by Keshav Rajput. The original 2024 notebooks are on the
[`archive/2024-submission`](https://github.com/happyc0der/AOMML/tree/archive/2024-submission) branch. The package,
tests and current notebook were written in 2026.

The California housing data comes from the 1990 US census, was published by R. Kelley Pace and Ronald Barry
(1997), and was downloaded through scikit-learn. The handwritten digits are the MNIST dataset.

## Licence

Copyright (C) 2024-2026 Keshav Rajput. The code is licensed under the GNU Affero General Public License v3.0
(AGPL-3.0-only); see [`LICENSE`](LICENSE). The licence does not cover the MNIST and California housing files in
`data/`, which belong to their creators and have their own terms.
