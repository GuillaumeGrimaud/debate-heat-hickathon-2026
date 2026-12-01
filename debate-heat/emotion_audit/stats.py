# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Least squares with fixed effects and standard errors clustered by sitting day (numpy only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

Z95 = 1.959963984540054


def dummies(values: pd.Series) -> np.ndarray:
    """One-hot encoding without the first level (absorbed by the intercept)."""
    d = pd.get_dummies(values.astype(str), drop_first=True, dtype=float)
    return d.to_numpy()


def ols_cluster(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and cluster-robust standard errors (CR1, Stata small-sample correction)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    codes, _ = pd.factorize(clusters)
    G = codes.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, codes, X * e[:, None])
    n, k = X.shape
    c = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    V = c * XtX_inv @ (S.T @ S) @ XtX_inv
    return beta, np.sqrt(np.clip(np.diag(V), 0, None))


def estimate(y: np.ndarray, key: np.ndarray, frame: pd.DataFrame, controls: list[str], cluster: np.ndarray) -> dict:
    """Coefficient of `key` (group indicator or year/10) with fixed effects for `controls`."""
    parts = [np.ones((len(y), 1)), key[:, None]] + [dummies(frame[c]) for c in controls if frame[c].nunique() > 1]
    X = np.hstack(parts)
    beta, se = ols_cluster(y, X, cluster)
    return {"d": float(beta[1]), "se": float(se[1]), "lo": float(beta[1] - Z95 * se[1]),
            "hi": float(beta[1] + Z95 * se[1]), "n": int(len(y)), "clusters": int(pd.Series(cluster).nunique())}
