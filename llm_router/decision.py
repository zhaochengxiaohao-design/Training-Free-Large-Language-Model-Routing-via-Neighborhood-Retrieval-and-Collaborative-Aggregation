"""Choose a candidate by predicted accuracy or an accuracy–cost trade-off."""
import numpy as np


def argmax_perf(pred, present):
    return np.argmax(np.where(present, pred, -np.inf), axis=1)


def route_alpha_costmat(pred, cost_mat, alpha, present):
    """Normalize predicted accuracy and cost across candidates for each query."""
    pm = np.where(present, pred, np.nan)
    rmin = np.nanmin(pm, 1, keepdims=True)
    rmax = np.nanmax(pm, 1, keepdims=True)
    nacc = (pm - rmin) / np.where(rmax > rmin, rmax - rmin, 1.0)
    cm = np.where(present, cost_mat, np.nan)
    cmin = np.nanmin(cm, 1, keepdims=True)
    cmax = np.nanmax(cm, 1, keepdims=True)
    ncost = (cm - cmin) / np.where(cmax > cmin, cmax - cmin, 1.0)
    bal = alpha * nacc + (1 - alpha) * (1.0 - ncost)
    return np.argmax(np.where(np.isnan(bal), -np.inf, bal), axis=1)
