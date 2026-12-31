# PPOA-Routing: Online Allocation with Differential Privacy

[Paper](https://arxiv.org/abs/2611.17554v1)

Jianyi Yang, Xingyu Zhou, Mostafa Mushsharat, and Shaolei Ren · NeurIPS (Spotlight) 2026

## Overview

This repository implements **PPOA-DMD** and **PPOA-FTRL**, two algorithms for online allocation with differential privacy, and runs them on a request routing problem. At each round, an edge system chooses one of 11 language models to handle an incoming request. It can skip the request to conserve energy. The goal is to maximize reward over 4,000 rounds with a shared energy budget.

## Features

- **PPOA-DMD** updates the dual price by projected mirror descent using noisy consumption at each round.
- **PPOA-FTRL** updates the dual price using cumulative consumption from a binary tree with Gaussian noise.
- The experiment uses 440 fixed RouterBench episodes. It runs entirely on the CPU with the included numerical data.

## Environment & Dependencies

Tested with Python 3.12 and NumPy 2.3.5. NumPy is the only external dependency.

## Installation

From the repository root, create an environment and install the pinned dependency.

```bash
conda create -n ppoa-routing python=3.12
conda activate ppoa-routing
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The default run evaluates both methods with ε = 10, δ = 0.01, step size η = 2,000, and seeds 42–46. It prints the means and writes `outputs/per_seed.csv` and `outputs/summary.csv`. Each run replaces these two files in its output directory. Git ignores `outputs/`.

To run one method or select a subset of seeds, use the following options.

```bash
python main.py --algorithm dmd --output-dir outputs/dmd
python main.py --algorithm ftrl --seeds 42 --output-dir outputs/ftrl-42
```

Use `--epsilon` and `--delta` to change the privacy parameters independently or together. Epsilon must be finite and greater than zero. Delta must be strictly between zero and one.

```bash
python main.py --epsilon 2 --output-dir outputs/epsilon-2
python main.py --delta 0.001 --output-dir outputs/delta-0.001
python main.py --algorithm ftrl --seeds 42 --epsilon 2 --delta 0.001 --output-dir outputs/ftrl-42-epsilon-2-delta-0.001
```

Use `--dmd-init` to change the initial dual price of PPOA-DMD, which defaults to 100. PPOA-FTRL always starts at 0.

## Code Structure

| Path | Contents |
|---|---|
| [main.py](main.py) | Command-line entry point |
| [Utils/algorithms.py](Utils/algorithms.py) | PPOA-DMD, PPOA-FTRL, noise scale, and tree aggregation |
| [Utils/experiment.py](Utils/experiment.py) | Data loading, default settings, and metrics |
| [Utils/offline.py](Utils/offline.py) | Offline benchmark |
| [Data/RouterBench](Data/RouterBench/) | Input data and its description |
| [tests](tests/) | Unit tests |

## Tests

```bash
python -m unittest discover -s tests -t .
```

To recompute the offline benchmark and compare it with the values in the data file, run `python -m Utils.offline`.

## Citation

```bibtex
@inproceedings{yang2026online,
  title     = {Online Allocation with Differential Privacy},
  author    = {Yang, Jianyi and Zhou, Xingyu and Mushsharat, Mostafa and Ren, Shaolei},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.17554v1}
}
```
