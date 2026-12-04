"""Sequence validation and bounded automatic mutation generation."""
from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

AA = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_MAX_SEQUENCE_LENGTH = 20_000


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    sequence: str
    mutations: str
    mutation_count: int
    positions_1based: tuple[int, ...]

    def to_dict(self):
        result = asdict(self)
        result["positions_1based"] = list(self.positions_1based)
        return result


def parse_fasta_or_sequence(value: str, max_length: int = DEFAULT_MAX_SEQUENCE_LENGTH) -> str:
    if not isinstance(value, str):
        raise ValueError("蛋白质序列必须是文本")
    lines = [line.strip() for line in value.replace("\r", "").split("\n") if line.strip()]
    if not lines:
        raise ValueError("请输入蛋白质序列或 FASTA")
    if lines[0].startswith(">"): 
        lines = [line for line in lines if not line.startswith(">")]
    sequence = re.sub(r"\s+", "", "".join(lines)).upper()
    if not sequence:
        raise ValueError("FASTA 中没有序列内容")
    if len(sequence) > max_length:
        raise ValueError(f"序列长度 {len(sequence)} 超过当前上限 {max_length} aa")
    invalid = sorted(set(sequence) - set(AA))
    if invalid:
        raise ValueError("只接受 20 种标准氨基酸；不支持字符：" + ", ".join(invalid))
    return sequence


def read_sequence_file(path: str | Path, max_length: int = DEFAULT_MAX_SEQUENCE_LENGTH) -> str:
    return parse_fasta_or_sequence(Path(path).read_text(encoding="utf-8-sig"), max_length)


def parse_protected_positions(value: str | Iterable[int] | None, sequence_length: int) -> set[int]:
    if value is None or value == "":
        return set()
    if isinstance(value, str):
        raw = [part.strip() for part in value.split(",") if part.strip()]
        try:
            positions = {int(part) for part in raw}
        except ValueError as error:
            raise ValueError("保护位点请使用逗号分隔的 1-based 整数，例如 12,45,106") from error
    else:
        positions = {int(item) for item in value}
    if any(position < 1 or position > sequence_length for position in positions):
        raise ValueError(f"保护位点必须在 1–{sequence_length} 范围内")
    return positions


def changed_positions(wild_type: str, variant: str) -> list[int]:
    if len(wild_type) != len(variant):
        raise ValueError("当前突变设计只接受等长替换，不支持插入/缺失")
    return [i for i, (left, right) in enumerate(zip(wild_type, variant)) if left != right]


def mutation_labels(wild_type: str, variant: str) -> str:
    return ";".join(f"{wild_type[i]}{i + 1}{variant[i]}" for i in changed_positions(wild_type, variant)) or "WT"


def _reservoir(items, limit: int, seed: int):
    """Uniform deterministic reservoir sample; does not materialize the full space."""
    rng = random.Random(seed)
    chosen = []
    total = 0
    for item in items:
        total += 1
        if len(chosen) < limit:
            chosen.append(item)
        else:
            index = rng.randrange(total)
            if index < limit:
                chosen[index] = item
    return chosen, total


def _candidate(wild_type: str, edits: tuple[tuple[int, str], ...], index: int, prefix: str) -> Candidate:
    sequence = list(wild_type)
    for position, residue in edits:
        sequence[position] = residue
    variant = "".join(sequence)
    return Candidate(
        candidate_id=f"{prefix}{index:06d}",
        sequence=variant,
        mutations=mutation_labels(wild_type, variant),
        mutation_count=len(edits),
        positions_1based=tuple(position + 1 for position, _ in edits),
    )


def generate_single_mutants(
    wild_type: str,
    protected_positions: set[int] | None = None,
    max_candidates: int = 5000,
    seed: int = 42,
):
    if max_candidates < 1:
        raise ValueError("max_candidates 必须大于 0")
    protected = protected_positions or set()
    eligible = [i for i in range(len(wild_type)) if i + 1 not in protected]
    total_possible = len(eligible) * 19
    edits = ((position, aa) for position in eligible for aa in AA if aa != wild_type[position])
    selected, _ = _reservoir(edits, max_candidates, seed)
    selected.sort(key=lambda item: (item[0], AA.index(item[1])))
    candidates = [_candidate(wild_type, (edit,), i + 1, "S") for i, edit in enumerate(selected)]
    return candidates, {"total_possible": total_possible, "returned": len(candidates),
                        "truncated": total_possible > len(candidates), "protected_positions": sorted(protected)}


def _evenly_spaced(values: list[int], limit: int) -> list[int]:
    if len(values) <= limit:
        return values
    if limit == 1:
        return [values[len(values) // 2]]
    indices = [round(i * (len(values) - 1) / (limit - 1)) for i in range(limit)]
    return [values[index] for index in indices]


def generate_double_mutants(
    wild_type: str,
    protected_positions: set[int] | None = None,
    max_candidates: int = 500,
    max_sites: int = 20,
    seed: int = 43,
):
    if max_candidates < 1 or max_sites < 2:
        raise ValueError("双点突变候选上限必须大于 0，max_sites 至少为 2")
    protected = protected_positions or set()
    eligible = [i for i in range(len(wild_type)) if i + 1 not in protected]
    selected_sites = _evenly_spaced(eligible, max_sites)

    def edits_iter():
        for left_index, left in enumerate(selected_sites):
            for right in selected_sites[left_index + 1:]:
                for aa_left in AA:
                    if aa_left == wild_type[left]:
                        continue
                    for aa_right in AA:
                        if aa_right == wild_type[right]:
                            continue
                        yield ((left, aa_left), (right, aa_right))

    selected, total = _reservoir(edits_iter(), max_candidates, seed)
    selected.sort(key=lambda item: (item[0][0], item[1][0], AA.index(item[0][1]), AA.index(item[1][1])))
    candidates = [_candidate(wild_type, edits, i + 1, "D") for i, edits in enumerate(selected)]
    return candidates, {"total_possible_with_selected_sites": total, "returned": len(candidates),
                        "truncated": total > len(candidates), "selected_sites_1based": [i + 1 for i in selected_sites],
                        "note": "双点候选只在均匀覆盖选出的有限位点集合内组合；不是全序列穷举。"}
