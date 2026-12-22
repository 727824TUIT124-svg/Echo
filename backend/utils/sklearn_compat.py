"""Cross-version scikit-learn compatibility helpers."""
from __future__ import annotations

import inspect
from typing import Any

from sklearn.linear_model import LogisticRegression

_LOGREG_SUPPORTS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def make_logistic_regression(c_val: float = 1.0, **kwargs: Any) -> LogisticRegression:
    """Build LogisticRegression without deprecation warnings across sklearn <1.10 and >=1.10.

    In scikit-learn >=1.10, `C` is deprecated in favor of `alpha = 1 / C`,
    which produces mathematically identical L2 regularization strength.
    """
    if c_val <= 0:
        raise ValueError(f"c_val must be positive, got {c_val}")
    if _LOGREG_SUPPORTS_ALPHA:
        return LogisticRegression(alpha=1.0 / float(c_val), **kwargs)
    return LogisticRegression(C=float(c_val), **kwargs)
