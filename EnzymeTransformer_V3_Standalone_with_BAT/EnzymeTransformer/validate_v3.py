"""Held-out validation for a real-label, track-specific V3 activity head."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch

from enzyme_lab.activity import ActivityPredictor
from enzyme_lab.esm2 import ESM2Config, ESM2Scorer
from enzyme_lab.metrics import regression_metrics
from train_activity import grouped_split, load_experimental_rows


def top1_screening_summary(rows, scores, direction="higher_better", repeats=100, seed=42, score_direction=None):
    """Evaluate one-candidate-per-parent selection against random and oracle choices."""
    grouped = {}
    for index, row in enumerate(rows):
        grouped.setdefault(row["parent_id"], []).append(index)
    if not grouped:
        return {"parents": 0}
    actual = [row["target_value"] for row in rows]
    choose_best = max if direction == "higher_better" else min
    choose_by_score = max if (score_direction or direction) == "higher_better" else min
    selected_actual, oracle_actual, regrets = [], [], []
    for indices in grouped.values():
        selected_index = choose_by_score(indices, key=lambda i: scores[i])
        oracle_value = choose_best(actual[i] for i in indices)
        selected_value = actual[selected_index]
        selected_actual.append(selected_value)
        oracle_actual.append(oracle_value)
        regrets.append(oracle_value - selected_value if direction == "higher_better" else selected_value - oracle_value)
    rng = random.Random(seed)
    random_means, random_regrets = [], []
    for _ in range(max(1, repeats)):
        chosen_values, chosen_regrets = [], []
        for indices in grouped.values():
            selected_value = actual[rng.choice(indices)]
            oracle_value = choose_best(actual[i] for i in indices)
            chosen_values.append(selected_value)
            chosen_regrets.append(oracle_value - selected_value if direction == "higher_better" else selected_value - oracle_value)
        random_means.append(sum(chosen_values) / len(chosen_values))
        random_regrets.append(sum(chosen_regrets) / len(chosen_regrets))
    return {
        "parents": len(grouped),
        "selected_mean_measured_target": sum(selected_actual) / len(selected_actual),
        "oracle_mean_measured_target": sum(oracle_actual) / len(oracle_actual),
        "mean_top1_regret": sum(regrets) / len(regrets),
        "random_mean_selected_target": sum(random_means) / len(random_means),
        "random_mean_top1_regret": sum(random_regrets) / len(random_regrets),
        "random_repeats": max(1, repeats),
    }


def main():
    parser = argparse.ArgumentParser(description="按 parent/homology 留出组验证 V3 活性头")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--track", required=True)
    parser.add_argument("--target-name")
    parser.add_argument("--target-unit")
    parser.add_argument("--out", default="runs/v3/validation")
    parser.add_argument("--random-repeats", type=int, default=100)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = payload["metadata"]
    rows, target_name, target_unit, _, target_direction, split_group_column = load_experimental_rows(
        Path(args.csv), args.track, args.target_name, args.target_unit
    )
    if metadata.get("track") != args.track:
        raise ValueError(f"checkpoint track={metadata.get('track')} 与参数 track={args.track} 不一致")
    if metadata.get("target_name") != target_name or metadata.get("target_unit") != target_unit:
        raise ValueError("当前 CSV 的 target_name/target_unit 与 checkpoint 元数据不一致")
    train_rows, val_rows, test_rows = grouped_split(rows, int(metadata.get("seed", 42)))
    train_groups = {row["split_group"] for row in train_rows}
    val_groups = {row["split_group"] for row in val_rows}
    test_groups = {row["split_group"] for row in test_rows}
    assert not (train_groups & val_groups or train_groups & test_groups or val_groups & test_groups)

    scorer = ESM2Scorer(ESM2Config(model_name=metadata["model_name"],
                                   window_size=int(metadata["window_size"]),
                                   overlap=int(metadata["overlap"])))
    predictor = ActivityPredictor(args.checkpoint, scorer)
    pairs = [(row["wt_sequence"], row["variant_sequence"]) for row in test_rows]
    predictions = predictor.predict_pairs(pairs)
    actual = [row["target_value"] for row in test_rows]
    activity_metrics = regression_metrics(actual, predictions)
    train_mean = sum(row["target_value"] for row in train_rows) / len(train_rows)
    mean_metrics = regression_metrics(actual, [train_mean] * len(actual))

    rng = random.Random(int(metadata.get("seed", 42)) + 99)
    train_values = [row["target_value"] for row in train_rows]
    random_mae, random_rmse, random_spearman = [], [], []
    for _ in range(max(1, args.random_repeats)):
        baseline = [rng.choice(train_values) for _ in actual]
        metrics = regression_metrics(actual, baseline)
        random_mae.append(metrics["mae"])
        random_rmse.append(metrics["rmse"])
        if metrics["spearman"] is not None:
            random_spearman.append(metrics["spearman"])

    esm_scores = [None] * len(test_rows)
    grouped = {}
    for index, row in enumerate(test_rows):
        grouped.setdefault(row["wt_sequence"], []).append((index, row["variant_sequence"]))
    for wt, entries in grouped.items():
        values = scorer.score_variants(wt, [variant for _, variant in entries])
        for (index, _), score in zip(entries, values):
            esm_scores[index] = score["esm2_delta_log_likelihood"]
    esm_spearman = regression_metrics(actual, esm_scores)["spearman"] if len(actual) else None
    activity_top1 = top1_screening_summary(test_rows, predictions, target_direction,
                                           args.random_repeats, int(metadata.get("seed", 42)) + 17)
    esm_top1 = top1_screening_summary(test_rows, esm_scores, target_direction,
                                     args.random_repeats, int(metadata.get("seed", 42)) + 29,
                                     score_direction="higher_better")

    report = {
        "track": args.track, "target_name": target_name, "target_unit": target_unit,
        "test_rows": len(test_rows), "test_groups": len(test_groups),
        "activity_head": activity_metrics, "train_mean_baseline": mean_metrics,
        "random_baseline": {
            "repeats": len(random_mae), "mean_mae": sum(random_mae) / len(random_mae),
            "mean_rmse": sum(random_rmse) / len(random_rmse),
            "mean_spearman": sum(random_spearman) / len(random_spearman) if random_spearman else None,
        },
        "esm2_compatibility_vs_activity_spearman_only": esm_spearman,
        "target_direction": target_direction,
        "activity_head_top1_screening": activity_top1,
        "esm2_compatibility_top1_screening": esm_top1,
        "note": "ESM-2 ΔLL 是序列兼容性，不是活性单位；只报告与实验标签的秩相关，不计算活性单位 MAE。",
        "split_group_column": metadata.get("split_group_column", split_group_column),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["track", "parent_id", "homology_group", "target_value", "activity_prediction", "esm2_delta_log_likelihood", "wt_sequence", "variant_sequence"])
        for row, pred, esm in zip(test_rows, predictions, esm_scores):
            writer.writerow([args.track, row["parent_id"], row.get("homology_group", ""), row["target_value"], pred, esm, row["wt_sequence"], row["variant_sequence"]])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
        axes[0].scatter(actual, predictions, alpha=0.75)
        low, high = min(actual + predictions), max(actual + predictions)
        axes[0].plot([low, high], [low, high], linestyle="--")
        axes[0].set(xlabel=f"Measured ({target_unit})", ylabel=f"Predicted ({target_unit})", title="Held-out parent groups")
        names = ["Activity head", "Train-mean", "Random mean"]
        values = [activity_metrics["mae"], mean_metrics["mae"], report["random_baseline"]["mean_mae"]]
        axes[1].bar(names, values)
        axes[1].set(ylabel=f"MAE ({target_unit})", title="Baseline comparison")
        axes[2].bar(["Activity head", "ESM-2", "Random"],
                    [activity_top1["mean_top1_regret"], esm_top1["mean_top1_regret"], activity_top1["random_mean_top1_regret"]])
        axes[2].set(ylabel=f"Top-1 regret ({target_unit})", title="One candidate per parent")
        fig.savefig(out / "validation.png", dpi=180)
        plt.close(fig)
    except ImportError:
        report["plot"] = "未生成：请安装 requirements-validation.txt 中的 matplotlib"
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
