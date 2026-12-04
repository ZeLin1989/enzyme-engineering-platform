import unittest
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from enzyme_lab.design import (
    generate_double_mutants, generate_single_mutants, parse_fasta_or_sequence,
    parse_protected_positions,
)
from enzyme_lab.esm2 import ESM2Scorer, ESM2Unavailable
from enzyme_lab.ranking import rank_candidates
from enzyme_lab.tracks import get_track, list_tracks
import web_v3
from web_v3 import DesignService
from train_activity import load_experimental_rows, grouped_split
from validate_v3 import top1_screening_summary


class SequenceTests(unittest.TestCase):
    def test_parse_multiline_fasta(self):
        self.assertEqual(parse_fasta_or_sequence(">x\nACDE\nFGH\n"), "ACDEFGH")

    def test_reject_nonstandard_residue(self):
        with self.assertRaises(ValueError):
            parse_fasta_or_sequence("ACDX")

    def test_length_limit(self):
        with self.assertRaises(ValueError):
            parse_fasta_or_sequence("A" * 11, max_length=10)

    def test_protected_positions_are_one_based(self):
        self.assertEqual(parse_protected_positions("1,3", 5), {1, 3})
        with self.assertRaises(ValueError):
            parse_protected_positions("0", 5)


class CandidateTests(unittest.TestCase):
    def test_single_mutant_count_and_protection(self):
        wt = "ACDE"
        candidates, meta = generate_single_mutants(wt, {2}, max_candidates=1000)
        self.assertEqual(meta["total_possible"], 57)
        self.assertEqual(len(candidates), 57)
        self.assertTrue(all("2" not in [str(p) for p in c.positions_1based] for c in candidates))
        self.assertTrue(all(c.mutation_count == 1 for c in candidates))
        self.assertTrue(all(c.candidate_id.startswith("S") for c in candidates))

    def test_long_sequence_candidate_generation_is_bounded(self):
        wt = "A" * 20_000
        candidates, meta = generate_single_mutants(wt, max_candidates=20, seed=9)
        self.assertEqual(meta["total_possible"], 380_000)
        self.assertEqual(len(candidates), 20)
        self.assertTrue(all(len(item.sequence) == 20_000 for item in candidates))

    def test_single_sampling_is_reproducible(self):
        wt = "ACDEFGHIKLMNPQRSTVWY" * 3
        a, ma = generate_single_mutants(wt, max_candidates=40, seed=7)
        b, mb = generate_single_mutants(wt, max_candidates=40, seed=7)
        self.assertEqual([x.mutations for x in a], [x.mutations for x in b])
        self.assertTrue(ma["truncated"])
        self.assertEqual(ma, mb)

    def test_double_mutants_bounded(self):
        candidates, meta = generate_double_mutants("ACDEFG", max_candidates=50, max_sites=4)
        self.assertEqual(len(candidates), 50)
        self.assertTrue(all(item.mutation_count == 2 for item in candidates))
        self.assertTrue(all(item.candidate_id.startswith("D") for item in candidates))
        self.assertTrue(meta["truncated"])
        self.assertEqual(len(meta["selected_sites_1based"]), 4)


class RankingTests(unittest.TestCase):
    def test_percentile_rank_and_missing_values(self):
        rows = [
            {"candidate_id": "a", "esm2_delta_log_likelihood": -2.0, "activity_delta": None},
            {"candidate_id": "b", "esm2_delta_log_likelihood": 1.0, "activity_delta": None},
            {"candidate_id": "c", "esm2_delta_log_likelihood": 0.0, "activity_delta": None},
        ]
        ranked = rank_candidates(rows, {"esm2_delta_log_likelihood": 1.0, "activity_delta": 0.0})
        self.assertEqual(ranked[0]["candidate_id"], "b")
        self.assertIsNone(ranked[-1].get("activity_delta"))


class TrackTests(unittest.TestCase):
    def test_registry_is_extensible_and_labels_are_descriptive(self):
        ids = {item["id"] for item in list_tracks()}
        self.assertTrue({"nitrogenase", "paclitaxel", "industrial_biocatalysis", "custom"}.issubset(ids))
        self.assertEqual(get_track("custom", "My enzyme") ["label"], "My enzyme")


class LongSequenceTests(unittest.TestCase):
    def test_overlapping_windows_cover_every_residue_once(self):
        scorer = ESM2Scorer.__new__(ESM2Scorer)
        scorer.max_residues = 900
        from enzyme_lab.esm2 import ESM2Config
        scorer.config = ESM2Config(window_size=900, overlap=128)
        for length in (1, 900, 901, 1600, 20000):
            ranges = scorer._window_ranges(length)
            covered = []
            for start, end, keep_start, keep_end in ranges:
                self.assertLessEqual(end - start, 900)
                covered.extend(range(keep_start, keep_end))
            self.assertEqual(covered, list(range(length)))

    def test_position_window_contains_mutation_for_long_sequence(self):
        scorer = ESM2Scorer.__new__(ESM2Scorer)
        scorer.max_residues = 900
        seq = "A" * 5000
        for position in (0, 499, 2500, 4999):
            start, end = scorer._window_for_position(seq, position)
            self.assertLessEqual(end - start, 900)
            self.assertTrue(start <= position < end)

    def test_masked_marginal_score_uses_alt_minus_wt_log_probability(self):
        class FakeTokenizer:
            mask_token = "<mask>"
            mask_token_id = 30
            unk_token_id = 0
            def __init__(self):
                self.ids = {aa: i + 1 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
            def __call__(self, text, add_special_tokens=True):
                ids = [31] + [30 if token == self.mask_token else self.ids[token] for token in text.split()] + [32]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
            def pad(self, features, return_tensors="pt"):
                width = max(len(item["input_ids"]) for item in features)
                ids, masks = [], []
                for item in features:
                    padding = width - len(item["input_ids"])
                    ids.append(item["input_ids"] + [0] * padding)
                    masks.append(item["attention_mask"] + [0] * padding)
                return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks)}
            def convert_tokens_to_ids(self, token):
                return self.ids.get(token, 0)
        class FakeBaseModel:
            def __call__(self, input_ids, attention_mask=None, return_dict=True):
                batch, length = input_ids.shape
                hidden = torch.zeros((batch, length, 4), dtype=torch.float32)
                return SimpleNamespace(last_hidden_state=hidden)
        class FakeLMHead:
            def __call__(self, hidden):
                return torch.arange(32, dtype=torch.float32).view(1, 32).expand(hidden.shape[0], 32).clone()
        class FakeModel:
            def __init__(self):
                self.esm = FakeBaseModel()
                self.lm_head = FakeLMHead()
        scorer = ESM2Scorer.__new__(ESM2Scorer)
        from enzyme_lab.esm2 import ESM2Config
        scorer.config = ESM2Config(batch_size=4)
        scorer.device = "cpu"
        scorer.tokenizer = FakeTokenizer()
        scorer.mask_token = "<mask>"
        scorer.mask_token_id = 30
        scorer.aa_order = "ACDEFGHIKLMNPQRSTVWY"
        scorer.aa_token_ids = scorer.tokenizer.ids
        scorer.aa_vocab_indices = [scorer.aa_token_ids[aa] for aa in scorer.aa_order]
        scorer.max_residues = 900
        scorer.model = FakeModel()
        score = scorer.score_variants("ACDE", ["VCDE", "ACDE"])
        self.assertAlmostEqual(score[0]["esm2_delta_log_likelihood"], 17.0, places=5)
        self.assertEqual(score[0]["esm2_mutation_count"], 1)
        self.assertEqual(score[1]["esm2_delta_log_likelihood"], 0.0)

    def test_missing_optional_dependency_is_explicit(self):
        # In environments without Transformers, initialization must fail clearly,
        # never substitute random weights or synthetic scores.
        try:
            import transformers  # noqa: F401
        except ImportError:
            with self.assertRaises(ESM2Unavailable):
                ESM2Scorer()


class ScreeningMetricTests(unittest.TestCase):
    def test_lower_is_better_target_but_esm_score_still_selects_high_compatibility(self):
        rows = [
            {"parent_id": "p1", "target_value": 1.0},
            {"parent_id": "p1", "target_value": 5.0},
        ]
        summary = top1_screening_summary(rows, [10.0, 0.0], direction="lower_better",
                                         repeats=5, seed=1, score_direction="higher_better")
        self.assertEqual(summary["mean_top1_regret"], 0.0)

    def test_activity_head_respects_lower_is_better_direction(self):
        rows = [
            {"parent_id": "p1", "target_value": 1.0},
            {"parent_id": "p1", "target_value": 5.0},
        ]
        summary = top1_screening_summary(rows, [1.2, 4.8], direction="lower_better", repeats=5, seed=1)
        self.assertAlmostEqual(summary["mean_top1_regret"], 0.0)


class WebServiceTests(unittest.TestCase):
    def test_generation_without_esm_has_no_fake_scores(self):
        service = DesignService()
        result = service.design({"track": "custom", "sequence": "ACDEFG", "max_candidates": 20})
        self.assertEqual(result["sequence_length"], 6)
        self.assertEqual(result["candidate_count"], 20)
        self.assertFalse(result["esm2_enabled"])
        self.assertTrue(all(row.get("esm2_delta_log_likelihood") is None for row in result["results"]))
        self.assertIn(result["design_id"], service.exports)
        exported = service.export_csv(result["design_id"]).decode("utf-8-sig")
        self.assertIn("sequence", exported.splitlines()[0])
        self.assertIn("ACDEFG", exported)


    def test_activity_head_registry_uses_sidecar_metadata(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            original = web_v3.ACTIVITY_DIR
            try:
                web_v3.ACTIVITY_DIR = Path(directory)
                checkpoint = Path(directory) / "nitrogenase_activity.pt"
                checkpoint.write_bytes(b"placeholder")
                checkpoint.with_suffix(".metrics.json").write_text(json.dumps({
                    "track": "nitrogenase", "target_name": "specific_activity", "target_unit": "U/mg",
                    "target_direction": "higher_better"
                }), encoding="utf-8")
                service = DesignService()
                heads = service.available_activity_heads()
                self.assertEqual(len(heads), 1)
                selected, metadata = service._select_activity_head("nitrogenase")
                self.assertEqual(selected, checkpoint)
                self.assertEqual(metadata["target_name"], "specific_activity")
            finally:
                web_v3.ACTIVITY_DIR = original


    def test_two_stage_activity_refinement_uses_esm_top128(self):
        class FakeScorer:
            config = SimpleNamespace(model_name="fake-esm")
            max_residues = 900
            def score_variants(self, wt, variants):
                return [{"esm2_delta_log_likelihood": -float(i),
                         "esm2_mean_delta_per_mutation": -float(i),
                         "esm2_mutation_count": 1} for i, _ in enumerate(variants)]
        class FakePredictor:
            def __init__(self, checkpoint_path, scorer):
                self.metadata = {"target_direction": "higher_better"}
            def predict(self, wt, variants):
                return [0.0] + [float(i + 1) for i in range(len(variants) - 1)]
        with tempfile.TemporaryDirectory() as directory:
            original = web_v3.ACTIVITY_DIR
            try:
                web_v3.ACTIVITY_DIR = Path(directory)
                checkpoint = Path(directory) / "nitrogenase_activity.pt"
                checkpoint.write_bytes(b"placeholder")
                checkpoint.with_suffix(".metrics.json").write_text(json.dumps({
                    "track": "nitrogenase", "target_name": "specific_activity", "target_unit": "U/mg",
                    "target_direction": "higher_better", "model_name": "fake-esm"
                }), encoding="utf-8")
                service = DesignService()
                fake_scorer = FakeScorer()
                service._get_scorer = lambda *args, **kwargs: fake_scorer
                with patch("enzyme_lab.activity.ActivityPredictor", FakePredictor):
                    result = service.design({"track": "nitrogenase", "sequence": "A" * 20,
                                             "max_candidates": 200, "use_esm2": True})
                self.assertEqual(result["candidate_count"], 200)
                self.assertEqual(result["activity_refined_count"], 128)
                self.assertTrue(result["activity_head_used"])
                self.assertTrue(all(row["ranking_stage"] == "activity_refined" for row in result["results"][:128]))
                self.assertTrue(all(row["ranking_stage"] == "esm_screen_only" for row in result["results"][128:]))
            finally:
                web_v3.ACTIVITY_DIR = original

    def test_esm_request_never_silently_falls_back(self):
        try:
            import transformers  # noqa: F401
        except ImportError:
            service = DesignService()
            with self.assertRaises(ESM2Unavailable):
                service.design({"track": "custom", "sequence": "ACDEFG", "use_esm2": True})


class ExperimentalDataTests(unittest.TestCase):
    def _write_csv(self, rows):
        temp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", newline="", encoding="utf-8")
        writer = csv.DictWriter(temp, fieldnames=["track", "parent_id", "wt_sequence", "variant_sequence", "target_value", "target_name", "target_unit", "target_direction", "assay_id", "homology_group"])
        writer.writeheader()
        writer.writerows(rows)
        temp.close()
        self.addCleanup(lambda: Path(temp.name).unlink(missing_ok=True))
        return Path(temp.name)

    def test_grouped_split_keeps_parent_groups_separate(self):
        rows = []
        for i in range(10):
            rows.append({"track": "nitrogenase", "parent_id": f"p{i}", "wt_sequence": "ACDEFG",
                         "variant_sequence": "VCDEFG", "target_value": str(i + 1),
                         "target_name": "specific_activity", "target_unit": "U/mg",
                         "target_direction": "higher_better", "assay_id": "assay1", "homology_group": f"h{i}"})
        path = self._write_csv(rows)
        loaded, name, unit, assay, direction, split_column = load_experimental_rows(path, "nitrogenase", None, None)
        train, val, test = grouped_split(loaded, 11)
        group_sets = [{r["split_group"] for r in part} for part in (train, val, test)]
        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])
        self.assertEqual((name, unit, assay, direction), ("specific_activity", "U/mg", "assay1", "higher_better"))
        self.assertEqual(split_column, "homology_group")


    def test_without_homology_uses_exact_wt_hash_to_prevent_parent_alias_leakage(self):
        rows = []
        for i in range(6):
            rows.append({"track": "nitrogenase", "parent_id": f"alias{i}", "wt_sequence": "ACDEFG",
                         "variant_sequence": "VCDEFG", "target_value": str(i + 1),
                         "target_name": "specific_activity", "target_unit": "U/mg",
                         "target_direction": "higher_better", "assay_id": "assay1", "homology_group": ""})
        path = self._write_csv(rows)
        loaded, _, _, _, _, split_column = load_experimental_rows(path, "nitrogenase", None, None)
        self.assertEqual(split_column, "exact WT sequence hash")
        self.assertEqual(len({row["split_group"] for row in loaded}), 1)

    def test_mixed_units_are_rejected(self):
        rows = []
        for i in range(6):
            rows.append({"track": "nitrogenase", "parent_id": f"p{i}", "wt_sequence": "ACDEFG",
                         "variant_sequence": "VCDEFG", "target_value": str(i + 1),
                         "target_name": "specific_activity", "target_unit": "U/mg" if i < 3 else "mU/mg",
                         "target_direction": "higher_better", "assay_id": "assay1", "homology_group": f"h{i}"})
        path = self._write_csv(rows)
        with self.assertRaises(ValueError):
            load_experimental_rows(path, "nitrogenase", None, None)


if __name__ == "__main__":
    unittest.main()
