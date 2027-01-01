import json
import tempfile
import unittest
from pathlib import Path

from phase2_validation.x369_training_dashboard import build_snapshot, grokking_state, point_from_receipt, write_html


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


if __name__ == "__main__":
    unittest.main()
