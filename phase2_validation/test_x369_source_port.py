import unittest

from x369_source_port import (
    FIBRE,
    SourcePortRefused,
    decode_history_to_source_observations,
    native9_from_semantic,
    rank_native9,
    source_observation_from_semantic,
    stage13_from_native9,
    unrank_native9,
)


class SourcePortTests(unittest.TestCase):
    def test_source_seed_inverse_and_address_roundtrip(self):
        native = native9_from_semantic((1, 0, -1), (0, 1, -1))
        self.assertEqual(native, (1, 0, -1, 0, 1, -1, 0, 0, 0))
        address = rank_native9(native)
        self.assertGreaterEqual(address, 0)
        self.assertLess(address, FIBRE)
        self.assertEqual(unrank_native9(address), native)

    def test_semantic_real_values_are_not_rounded(self):
        with self.assertRaises(SourcePortRefused):
            native9_from_semantic((1.0, 0.25, -1.0), (0, 1, -1))

    def test_stage13_requires_explicit_four_residuals(self):
        native = native9_from_semantic((0, 0, 0), (1, 0, -1))
        with self.assertRaises(SourcePortRefused):
            stage13_from_native9(native, (0, 0, 0))
        self.assertEqual(len(stage13_from_native9(native, (0, 0, 0, 1))), 13)

    def test_decoder_bridge_emits_native_source_address(self):
        def decoder(_history):
            return ((1, 0, -1), (0, 1, -1))

        indices = {
            "history": "h0",
            "physical_time": 2000,
            "refinement": 0,
            "frobenius": 0,
            "version": "checkpoint",
        }
        rows = decode_history_to_source_observations(
            b"history",
            decoder,
            indices_for=lambda row, native, _source: indices,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].native9, (1, 0, -1, 0, 1, -1, 0, 0, 0))
        self.assertEqual(rows[0].source_address, rank_native9(rows[0].native9))
        self.assertIsNone(rows[0].source13)

    def test_decoder_bridge_rejects_nonternary_checkpoint_state(self):
        def decoder(_history):
            return ((1.0, 0.25, -1.0), (0, 1, -1))

        with self.assertRaises(SourcePortRefused):
            decode_history_to_source_observations(
                b"history",
                decoder,
                indices_for=lambda row, native, _source: {
                    "history": 1,
                    "physical_time": 2,
                    "refinement": 3,
                    "frobenius": 4,
                    "version": 5,
                },
            )


if __name__ == "__main__":
    unittest.main()
