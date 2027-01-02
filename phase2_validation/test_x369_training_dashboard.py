import json
import tempfile
import unittest
from pathlib import Path

from phase2_validation.x369_training_dashboard import (
    attention_summary,
    build_inspection,
    build_snapshot,
    grokking_state,
    point_from_receipt,
    topk_tokens,
    write_html,
    steering_records,
)


class TrainingDashboardTests(unittest.TestCase):
    def test_single_receipt_is_not_called_grokking(self):
        state = grokking_state([{"step": 1, "dev_exact_pct": 37.3264}])
        self.assertEqual(state["state"], "insufficient_trajectory")

    def test_detects_transition_candidate(self):
        points = [
            {"step": 1, "dev_exact_pct": 20.0},
            {"step": 2, "dev_exact_pct": 24.0},
            {"step": 3, "dev_exact_pct": 65.0},
        ]
        self.assertEqual(grokking_state(points)["state"], "transition_candidate")

    def test_receipt_projection_and_html(self):
        receipt = {"status": "accepted", "training_transitions": 10, "manifest_matches_pipeline": True,
                   "base_build": {"gpu_fibre_readout_parity": True},
                   "twenty_epoch_training": {"sampled_transitions": 10, "dev_exact_pct": 37.3264,
                     "gpu_train_tok_per_s": 1.0, "end_to_end_tok_per_s": .5,
                     "heldout_exact_pct": {"agda": 1.0}}}
        point = point_from_receipt(receipt)
        snapshot = build_snapshot([point], receipt=receipt)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.html"
            write_html(snapshot, path)
            self.assertIn("X369 resident training", path.read_text())
        self.assertTrue(snapshot["acceptance"]["manifest_matches_pipeline"])

    def test_topk_is_stable_and_normalized(self):
        result = topk_tokens([1.0, 3.0, 2.0], token_labels=["a", "b", "c"], k=2)
        self.assertEqual([row["token"] for row in result["topk"]], ["b", "c"])
        self.assertGreater(sum(row["probability"] for row in result["topk"]), 0.0)
        self.assertLess(sum(row["probability"] for row in result["topk"]), 1.0)
        self.assertGreater(result["margin"], 0.0)

    def test_inspection_keeps_missing_evidence_explicit(self):
        inspection = build_inspection([{"input_token": "a", "target_token": "b", "predicted_token": "c"}])
        self.assertEqual(inspection["steps"][0]["prediction"]["status"], "not_emitted")
        self.assertEqual(inspection["steps"][0]["attention"]["status"], "not_emitted")

    def test_inspection_normalizes_logits_and_routing(self):
        inspection = build_inspection([{
            "input_token": "a",
            "target_token": "b",
            "predicted_token": "b",
            "logits": [0.0, 2.0, 1.0],
            "token_labels": ["a", "b", "c"],
            "routing": [[0.1, 0.9], [0.8, 0.2]],
            "query_tokens": ["a", "b"],
            "key_tokens": ["a", "b"],
        }], top_k=2)
        step = inspection["steps"][0]
        self.assertEqual(step["prediction"]["topk"][0]["token"], "b")
        self.assertEqual(step["attention"]["row_summaries"][0]["peak_key"], "b")

    def test_steering_guide_becomes_real_non_logit_token_events(self):
        inspection = build_inspection(steering_records({"entries": [{
            "got": "s", "expected": ".", "context_tail": "tail",
            "tag": 144, "delta_res_indices": [1], "delta_res_trits": [-1],
            "l0_neurons": 1,
        }]}, source="steering-guide.json"))
        step = inspection["steps"][0]
        self.assertEqual(step["predicted_token"], "s")
        self.assertEqual(step["prediction"]["status"], "steering_only")
        self.assertEqual(step["steering"]["delta_res_trits"], [-1])

    def test_attention_rejects_ragged_matrix(self):
        with self.assertRaises(ValueError):
            attention_summary([[1.0], [1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
