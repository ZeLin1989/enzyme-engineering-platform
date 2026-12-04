"""Train one track/assay-specific regression head from measured enzyme data.

The ESM-2 backbone is frozen. Only the small activity head is optimized.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from enzyme_lab.activity import ActivityHead
from enzyme_lab.design import parse_fasta_or_sequence
from enzyme_lab.esm2 import ESM2Config, ESM2Scorer
from enzyme_lab.metrics import regression_metrics

REQUIRED = {"track", "parent_id", "wt_sequence", "variant_sequence", "target_value", "target_name", "target_unit"}


def load_experimental_rows(path: Path, track: str, target_name: str | None, target_unit: str | None):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError("CSV 缺少列：" + ", ".join(sorted(REQUIRED - set(reader.fieldnames or []))))
        rows = []
        for line_no, raw in enumerate(reader, start=2):
            if raw["track"].strip() != track:
                continue
            wt = parse_fasta_or_sequence(raw["wt_sequence"])
            variant = parse_fasta_or_sequence(raw["variant_sequence"])
            if len(wt) != len(variant):
                raise ValueError(f"第 {line_no} 行 WT/variant 长度不同；当前训练器只支持等长替换")
            try:
                target = float(raw["target_value"])
            except ValueError as error:
                raise ValueError(f"第 {line_no} 行 target_value 不是数字") from error
            if not math.isfinite(target):
                raise ValueError(f"第 {line_no} 行 target_value 不是有限值")
            if not raw["parent_id"].strip() or not raw["target_name"].strip() or not raw["target_unit"].strip():
                raise ValueError(f"第 {line_no} 行 parent_id / target_name / target_unit 不能为空")
            rows.append({**raw, "wt_sequence": wt, "variant_sequence": variant, "target_value": target,
                         "parent_id": raw["parent_id"].strip(), "target_name": raw["target_name"].strip(),
                         "target_unit": raw["target_unit"].strip()})
    if not rows:
        raise ValueError(f"没有找到 track={track!r} 的实验数据")
    names = {row["target_name"] for row in rows}
    units = {row["target_unit"] for row in rows}
    if target_name:
        rows = [row for row in rows if row["target_name"] == target_name]
        names = {row["target_name"] for row in rows}
    if target_unit:
        rows = [row for row in rows if row["target_unit"] == target_unit]
        units = {row["target_unit"] for row in rows}
    if not rows:
        raise ValueError(f"筛选条件下没有数据：track={track!r}, target_name={target_name!r}, target_unit={target_unit!r}")
    if len(names) != 1 or len(units) != 1:
        raise ValueError("一次训练只能使用同一种 target_name 和 target_unit；不同指标/单位必须分开训练")
    directions = {row.get("target_direction", "higher_better").strip() or "higher_better" for row in rows}
    if not directions.issubset({"higher_better", "lower_better"}) or len(directions) != 1:
        raise ValueError("target_direction 只能统一为 higher_better 或 lower_better")
    assay_values = [row.get("assay_id", "").strip() for row in rows]
    if any(assay_values) and not all(assay_values):
        raise ValueError("assay_id 不能只填写一部分；请统一填写一个测定条件 ID，或全部留空")
    assays = set(assay_values) - {""}
    if len(assays) > 1:
        raise ValueError("检测到多个 assay_id。请先按可比测定条件筛选为单一 assay，再训练")
    parent_sequences = {}
    for row in rows:
        previous = parent_sequences.setdefault(row["parent_id"], row["wt_sequence"])
        if previous != row["wt_sequence"]:
            raise ValueError(f"parent_id={row['parent_id']} 对应多个 WT 序列")
    homology_values = [row.get("homology_group", "").strip() for row in rows]
    if any(homology_values) and not all(homology_values):
        raise ValueError("homology_group 不能只填写一部分；请全部填写同源簇，或全部留空")
    for row, group in zip(rows, homology_values):
        if group:
            row["split_group"] = "homology:" + group
        else:
            sequence_hash = hashlib.sha256(row["wt_sequence"].encode("ascii")).hexdigest()[:20]
            row["split_group"] = "wt_sequence:" + sequence_hash
    split_group_column = "homology_group" if any(homology_values) else "exact WT sequence hash"
    return rows, next(iter(names)), next(iter(units)), (next(iter(assays)) if assays else "not_provided"), next(iter(directions)), split_group_column


def grouped_split(rows, seed=42):
    groups = sorted({row["split_group"] for row in rows})
    if len(groups) < 5:
        raise ValueError(f"至少需要 5 个独立 parent/homology groups，当前只有 {len(groups)}")
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test = max(1, round(len(groups) * 0.15))
    n_val = max(1, round(len(groups) * 0.15))
    if len(groups) - n_test - n_val < 2:
        n_test = n_val = 1
    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test:n_test + n_val])
    train_groups = set(groups[n_test + n_val:])
    parts = tuple([row for row in rows if row["split_group"] in selected]
                  for selected in (train_groups, val_groups, test_groups))
    if not all(parts):
        raise ValueError("按 parent/homology 分组后 train/validation/test 有空集合；请增加独立分组")
    return parts


def main():
    parser = argparse.ArgumentParser(description="冻结 ESM-2 + 赛道/测定条件专属活性回归头")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--track", required=True)
    parser.add_argument("--target-name")
    parser.add_argument("--target-unit")
    parser.add_argument("--model-name", default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--window-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="默认按 track_target 自动命名到 models/activity_heads/")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rows, target_name, target_unit, assay_id, target_direction, split_group_column = load_experimental_rows(
        Path(args.csv), args.track, args.target_name, args.target_unit
    )
    train_rows, val_rows, test_rows = grouped_split(rows, args.seed)
    groups = [{row["split_group"] for row in part} for part in (train_rows, val_rows, test_rows)]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError("分组泄漏：train/validation/test 存在重叠 group")

    scorer = ESM2Scorer(ESM2Config(model_name=args.model_name, window_size=args.window_size,
                                   overlap=args.overlap, local_files_only=args.local_files_only))
    unique_sequences = sorted({row[key] for row in rows for key in ("wt_sequence", "variant_sequence")})
    embeddings = {sequence: scorer.embed_sequence(sequence) for sequence in unique_sequences}
    features = {}
    for row in rows:
        wt = embeddings[row["wt_sequence"]]
        variant = embeddings[row["variant_sequence"]]
        delta = variant - wt
        features[id(row)] = torch.cat([wt, variant, delta, delta.abs()])

    train_mean = sum(row["target_value"] for row in train_rows) / len(train_rows)
    train_std = math.sqrt(sum((row["target_value"] - train_mean) ** 2 for row in train_rows) / max(1, len(train_rows) - 1))
    if train_std < 1e-8:
        train_std = 1.0

    def tensors(part):
        x = torch.stack([features[id(row)] for row in part])
        y = torch.tensor([(row["target_value"] - train_mean) / train_std for row in part], dtype=torch.float32)
        return x, y

    train_x, train_y = tensors(train_rows)
    val_x, _ = tensors(val_rows)
    test_x, _ = tensors(test_rows)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)
    model = ActivityHead(scorer.hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_state, best_val, best_epoch, patience = None, float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x[:, :scorer.hidden_size], x[:, scorer.hidden_size:scorer.hidden_size * 2]), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_pred = model(val_x[:, :scorer.hidden_size], val_x[:, scorer.hidden_size:scorer.hidden_size * 2])
            val_pred_raw = (val_pred * train_std + train_mean).tolist()
        val_mae = regression_metrics([row["target_value"] for row in val_rows], val_pred_raw)["mae"]
        print(f"epoch={epoch:03d} validation_MAE={val_mae:.6g} {target_unit}", flush=True)
        if val_mae < best_val:
            best_val, best_epoch, patience = val_mae, epoch, 0
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        test_pred = model(test_x[:, :scorer.hidden_size], test_x[:, scorer.hidden_size:scorer.hidden_size * 2])
        test_pred_raw = (test_pred * train_std + train_mean).tolist()
    test_actual = [row["target_value"] for row in test_rows]
    test_metrics = regression_metrics(test_actual, test_pred_raw)
    mean_baseline = regression_metrics(test_actual, [train_mean] * len(test_actual))

    metadata = {
        "track": args.track, "target_name": target_name, "target_unit": target_unit,
        "assay_id": assay_id, "target_direction": target_direction,
        "model_name": args.model_name, "hidden_size": scorer.hidden_size,
        "window_size": scorer.max_residues, "overlap": args.overlap,
        "target_mean_train": train_mean, "target_std_train": train_std,
        "best_epoch": best_epoch, "validation_mae": best_val, "test_metrics": test_metrics,
        "train_mean_baseline_metrics": mean_baseline,
        "split_counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "split_group_counts": {"train": len(groups[0]), "validation": len(groups[1]), "test": len(groups[2])},
        "split_group_column": split_group_column,
        "label_provenance": "user-provided experimental labels; provenance not independently verified",
        "seed": args.seed,
    }
    if args.out:
        output = Path(args.out)
    else:
        import re
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", target_name).strip("_") or "target"
        output = Path("models/activity_heads") / f"{args.track}_{slug}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "metadata": metadata}, output)
    output.with_suffix(".metrics.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
