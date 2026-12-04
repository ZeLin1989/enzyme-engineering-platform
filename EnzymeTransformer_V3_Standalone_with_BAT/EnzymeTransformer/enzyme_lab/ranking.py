"""Transparent rank aggregation for available, explicitly named score components."""


def _percentile(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    if len(values) == 1:
        return [1.0]
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        percentile = ((start + end - 1) / 2) / (len(order) - 1)
        for j in range(start, end):
            result[order[j]] = percentile
        start = end
    return result


def rank_candidates(rows, weights=None):
    """Rank only by present score components; no absent component is imputed."""
    weights = weights or {"esm2_delta_log_likelihood": 1.0, "activity_delta": 1.0}
    components = [key for key, weight in weights.items()
                  if weight > 0 and any(row.get(key) is not None for row in rows)]
    percentile_scores = {}
    for key in components:
        valid_indices = [i for i, row in enumerate(rows) if row.get(key) is not None]
        values = [float(rows[i][key]) for i in valid_indices]
        ranks = _percentile(values)
        percentile_scores[key] = {i: ranks[j] for j, i in enumerate(valid_indices)}
    for index, row in enumerate(rows):
        available = [(key, float(weights[key]), percentile_scores[key][index])
                     for key in components if index in percentile_scores[key]]
        if not available:
            row["composite_rank_score"] = None
            row["rank_components"] = {}
            continue
        denominator = sum(weight for _, weight, _ in available)
        row["composite_rank_score"] = sum(weight * score for _, weight, score in available) / denominator
        row["rank_components"] = {key: score for key, _, score in available}
    return sorted(rows, key=lambda row: (row["composite_rank_score"] is not None,
                                         row["composite_rank_score"] if row["composite_rank_score"] is not None else -1),
                  reverse=True)
