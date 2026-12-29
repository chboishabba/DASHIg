import unittest
from pathlib import Path

from x369_native_source_address import (
    advance_native9,
    iter_native_x369_addresses,
    native9_from_source_seed,
    rank_native9,
)


class NativeFusedShaderTests(unittest.TestCase):
    def test_token_histogram_and_credit_are_one_kernel(self):
        shader = Path(__file__).with_name("x369_fused_token_credit.wgsl").read_text()
        for marker in (
            "var<workgroup> local_hist",
            "atomicAdd(&local_hist",
            "workgroupBarrier();",
            "atomicAdd(&cumulative[site_index]",
            "@compute @workgroup_size(256)",
        ):
            self.assertIn(marker, shader)
        self.assertNotIn("decode_history", shader)

    def test_shader_contains_native_address_and_learner_fusion(self):
        shader = Path(__file__).with_name("x369_native_resident_learner.wgsl").read_text()
        for marker in (
            "fn apply_control",
            "fn native_rank",
            "fn read_pulled_fine",
            "let source_value = read_pulled_fine",
            "addresses[row] = address",
            "atomicAdd(&metrics[1]",
            "@compute @workgroup_size(64)",
        ):
            self.assertIn(marker, shader)
        self.assertNotIn("decode_history", shader)

    def test_shader_control_order_matches_source_group_order(self):
        seed = (1, 0, 0, 0, 1, -1, 0, 0, 0)
        controls = (4, 9, 2, 11)
        state = seed
        for prefix, (item, control) in enumerate(
            zip(iter_native_x369_addresses(seed, controls), controls), 1
        ):
            state = advance_native9(state, control)
            self.assertEqual(item.native9, state)
            self.assertEqual(item.source_address, rank_native9(state))
            self.assertEqual(item.native9, native9_from_source_seed(seed, controls[:prefix]))


if __name__ == "__main__":
    unittest.main()
