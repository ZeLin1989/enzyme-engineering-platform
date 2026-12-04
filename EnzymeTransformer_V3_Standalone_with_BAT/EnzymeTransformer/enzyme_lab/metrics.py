"""Regression metrics, including Spearman correlation with average ties."""
import math

import torch


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(order)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            ranks[index] = (start + 1 + end) / 2
        start = end
    return torch.tensor(ranks, dtype=torch.float64)


def regression_metrics(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Expected nonempty paired metric values")
    errors = [p - a for a, p in zip(actual, predicted)]
    left, right = average_ranks(actual), average_ranks(predicted)
    left, right = left - left.mean(), right - right.mean()
    scale = left.norm() * right.norm()
    return {
        "n": len(errors),
        "mae": sum(abs(error) for error in errors) / len(errors),
        "rmse": math.sqrt(sum(error ** 2 for error in errors) / len(errors)),
        "spearman": float(left.dot(right) / scale) if scale > 0 else None,
    }

