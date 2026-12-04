"""V3-only command line interface for enzyme mutation design."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .design import (
    generate_double_mutants,
    generate_single_mutants,
    parse_fasta_or_sequence,
    parse_protected_positions,
    read_sequence_file,
)
from .ranking import rank_candidates
from .tracks import TRACKS


def design(args):
    sequence = read_sequence_file(args.fasta) if args.fasta else parse_fasta_or_sequence(args.sequence)
    protected = parse_protected_positions(args.protected_positions, len(sequence))

    single, single_meta = generate_single_mutants(
        sequence, protected, min(args.max_candidates, 5000), args.seed
    )
    candidates = [item.to_dict() | {"candidate_type": "single"} for item in single]

    double_meta = None
    if args.include_double:
        double, double_meta = generate_double_mutants(
            sequence,
            protected,
            min(args.max_double_candidates, 1000),
            args.double_site_limit,
            args.seed + 1,
        )
        candidates.extend(item.to_dict() | {"candidate_type": "double"} for item in double)

    if args.esm2:
        from .esm2 import ESM2Config, ESM2Scorer

        scorer = ESM2Scorer(
            ESM2Config(
                model_name=args.model_name,
                window_size=args.window_size,
                overlap=args.overlap,
                batch_size=args.batch_size,
                local_files_only=args.local_files_only,
            )
        )
        scores = scorer.score_variants(sequence, [item["sequence"] for item in candidates])
        for item, score in zip(candidates, scores):
            item.update(score)

    ranked = rank_candidates(
        candidates,
        {"esm2_delta_log_likelihood": 1.0} if args.esm2 else {},
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "rank", "candidate_id", "candidate_type", "mutations", "mutation_count",
        "positions_1based", "esm2_delta_log_likelihood",
        "esm2_mean_delta_per_mutation", "wild_type", "sequence",
    ]
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for index, row in enumerate(ranked, 1):
            row["rank"] = index if args.esm2 else ""
            row["positions_1based"] = ";".join(map(str, row["positions_1based"]))
            row["wild_type"] = sequence
            writer.writerow(row)

    report = {
        "platform_version": "3.0.0",
        "track": args.track,
        "sequence_length": len(sequence),
        "single": single_meta,
        "double": double_meta,
        "candidate_count": len(ranked),
        "esm2_enabled": args.esm2,
        "esm2_model": args.model_name if args.esm2 else None,
        "score_semantics": (
            "sequence-model compatibility; not enzyme activity" if args.esm2 else None
        ),
        "output_csv": str(output.resolve()),
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        prog="python -m enzyme_lab",
        description="EnzymeTransformer V3 multi-track mutation design",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    design_parser = commands.add_parser(
        "design", help="自动生成酶突变候选，可选真实 ESM-2 评分"
    )
    design_parser.add_argument("--track", default="custom", choices=tuple(TRACKS))
    source = design_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence")
    source.add_argument("--fasta")
    design_parser.add_argument("--protected-positions", default="")
    design_parser.add_argument("--max-candidates", type=int, default=2000)
    design_parser.add_argument("--include-double", action="store_true")
    design_parser.add_argument("--max-double-candidates", type=int, default=300)
    design_parser.add_argument("--double-site-limit", type=int, default=20)
    design_parser.add_argument("--seed", type=int, default=42)
    design_parser.add_argument("--esm2", action="store_true")
    design_parser.add_argument("--model-name", default="facebook/esm2_t6_8M_UR50D")
    design_parser.add_argument("--local-files-only", action="store_true")
    design_parser.add_argument("--window-size", type=int, default=900)
    design_parser.add_argument("--overlap", type=int, default=128)
    design_parser.add_argument("--batch-size", type=int, default=2)
    design_parser.add_argument("--out", default="runs/v3/design_candidates.csv")

    args = parser.parse_args()
    try:
        if args.max_candidates < 1:
            raise ValueError("--max-candidates 必须大于 0")
        if args.max_double_candidates < 1:
            raise ValueError("--max-double-candidates 必须大于 0")
        if args.double_site_limit < 2:
            raise ValueError("--double-site-limit 必须至少为 2")
        design(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
