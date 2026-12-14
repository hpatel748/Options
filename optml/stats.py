import numpy as np


def hac_t(x, lag: int, min_n: int = 20) -> float:
    """t-stat of the mean with a Newey-West variance, for overlapping returns."""
    x = np.asarray(x, float)
    n = len(x)
    if n < min_n:
        return np.nan
    e = x - x.mean()
    v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
    return float(x.mean() / np.sqrt(v / n)) if v > 0 else np.nan
