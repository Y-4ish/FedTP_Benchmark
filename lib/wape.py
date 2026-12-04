"""Percentage forecast error in the original target units."""

import math

import numpy as np


def sum_abs(values):
    return float(np.abs(values).sum(dtype=np.float64))


def wape_percent(absolute_error, absolute_target):
    """Return percentage WAPE with no sample threshold."""
    return 100.0 * absolute_error / absolute_target if absolute_target > 0 else math.nan


def pooled_wape(rows, *, numerator_key, target_key):
    """Combine percentage-scaled numerators and raw target totals."""
    try:
        parts = [(float(row[numerator_key]), float(row[target_key])) for row in rows]
    except (KeyError, ValueError, TypeError):
        return "N/A"
    if not parts or any(not math.isfinite(x) or x < 0 for pair in parts for x in pair):
        return "N/A"
    total_target = sum(target for _, target in parts)
    if total_target <= 0:
        return "N/A"
    return round(sum(numerator for numerator, _ in parts) / total_target, 4)


def client_mean_wape(rows):
    """Compute an equal-client mean when every client's WAPE is available."""
    try:
        values = [float(row["wape"]) for row in rows]
    except (KeyError, ValueError, TypeError):
        return "N/A"
    if not values or any(not math.isfinite(value) for value in values):
        return "N/A"
    return round(sum(values) / len(values), 4)
