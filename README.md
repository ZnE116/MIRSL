# MIRSL

Python implementation of **"Multiple Imputation and Reliable Structure Learning for Incomplete Multi-View Unsupervised Feature Selection"**, IEEE Transactions on Circuits and Systems for Video Technology, 2026.

MIRSL has two stages:

1. **Multiple imputation (Algorithm 1).** Missing views are filled by ridge regression on the concatenated views. The process is repeated `R` times with independent seeds and the results are averaged.
2. **Reliable structure learning (Algorithm 2).** View-specific feature selection matrices `W^(v)` are learned together with a shared representation `F`. Self-paced sample selection, Hessian regularization, and a low-rank tensor over co-association matrices make this stage robust to imputation errors.

Features are ranked by the row ℓ2-norms of `{W^(v)}` and the top-ranked ones are kept.

## Requirements

- Python ≥ 3.8
- numpy, scipy, scikit-learn

```bash
pip install -r requirements.txt
```

## Repository structure

```
MIRSL/
├── demo.py                    # One-click demo on handwritten with 50% missing views
├── mirsl/
│   └── mirsl.py               # The method: multiple_imputation (Stage 1) and MIRSL (Stage 2)
├── evaluation/
│   ├── evaluate.py            # Full evaluation with all settings on the command line
│   └── feature_selection.py   # Feature ranking and selection from {W^(v)}
└── data/                      # handwritten with 10%-50% missing views
    ├── handwritten_incomplete_mr10.mat
    ├── handwritten_incomplete_mr20.mat
    ├── handwritten_incomplete_mr30.mat
    ├── handwritten_incomplete_mr40.mat
    └── handwritten_incomplete_mr50.mat
```

## Quick start

```bash
python demo.py
```

The demo prints the mean ± std of ACC, NMI, and ARI (20 k-means runs) for feature selection ratios from 5% to 50%.

Run on any dataset with chosen parameters:

```bash
python evaluation/evaluate.py --data ./data/handwritten_incomplete_mr50.mat \
       --alpha 0.1 --beta 0.1 --lam 100 --gamma 100
```

The parameters above (`alpha=0.1, beta=0.1, lam=100, gamma=100`) are the recommended setting for the handwritten dataset and are also used in `demo.py`.

Run `python evaluation/evaluate.py -h` to see all options. Pass `--original` to use the plain dense solvers instead of the accelerated ones. Both give the same model up to floating-point round-off.

### Use as a library

```python
from mirsl import multiple_imputation, MIRSL

X_hat = multiple_imputation(X_list, mask)             # list of completed (n, d_v) arrays
model = MIRSL(n_clusters=c, alpha=1, beta=1, lam=1, gamma=1).fit(X_hat)
W = model.W_                                          # list of (d_v, c) matrices
```

## Data format

Each dataset is a `.mat` file with these variables:

| Variable | Shape | Meaning |
|---|---|---|
| `X` | 1 × V cell | `X{v}` is an n × d_v matrix. Rows of missing views may hold any value (e.g. 0 or NaN); they are ignored. |
| `Y` | n × 1 | Ground-truth labels, used only for evaluation. |
| `mask` | n × V | `mask(i, v) = 1` if view `v` of sample `i` is observed, 0 otherwise. Optional: if absent, rows that are entirely NaN are treated as missing. |

## Parameters

| Parameter | Meaning | Setting in the paper |
|---|---|---|
| `alpha` | weight of ‖W^(v)‖_{2,1} | grid search over {1e-2, 1e-1, 1, 1e1, 1e2} |
| `beta` | weight of ‖M − FFᵀ‖²_F | same grid |
| `lam` | weight of Tr(Fᵀ H F) (λ in the paper) | same grid |
| `gamma` | weight of the tensor nuclear norm | same grid |
| `K` | regression predictors for imputation | 40 |
| `B` | base partitions per view | 10 |
| `n_neighbors`, `q` | Hessian neighborhood size N_K, tangent-space dimension | 10, 2 |
| `sigma0`, `sigma_max` | initial and maximum sample participation ratio | 0.2, 0.8 |

## Citation

If you find this code useful, please cite:

```bibtex
@article{zeng2026mirsl,
  title   = {Multiple Imputation and Reliable Structure Learning for Incomplete Multi-View Unsupervised Feature Selection},
  author  = {Zeng, H. and Shi, Y. and Yang, K. and Zhu, J. and Suandi, S. A. and Yu, Z. and Zeng, H.},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
