import unittest

from x369_native_source_address import (
    FIBRE,
    NativeAddressRefused,
    NativeX369Address,
    advance_native9,
    iter_native_x369_addresses,
    native9_from_source_seed,
    rank_native9,
    source_address_from_seed,
    unrank_native9,
)


class NativeX369AddressTests(unittest.TestCase):
    def test_identity_source_seed(self):
        seed = (1, 0, 0, 0, 1, -1, 0, 0, 0)
        native = native9_from_source_seed(seed)
        self.assertEqual(native, seed)
        self.assertEqual(unrank_native9(rank_native9(native)), native)

    def test_existing_x369_action_is_used(self):
        seed = (1, 0, 0, 0, 1, -1, 0, 0, 0)
        first = native9_from_source_seed(seed, (4,))
        self.assertEqual(first[:3], (0, 0, 1))
        self.assertEqual(first[3:6], (1, -1, 0))
        self.assertEqual(first[6:], (0, 0, 0))

    def test_address_is_bounded(self):
        address = source_address_from_seed((0, 0, 0, 1, 1, 1, 0, 0, 0), range(12))
        self.assertGreaterEqual(address, 0)
        self.assertLess(address, FIBRE)
        packet = NativeX369Address.from_seed(
            (0, 0, 0, 1, 1, 1, 0, 0, 0), range(12)
        )
        self.assertEqual(packet.source_address, address)

    def test_refuses_wrong_source_seed(self):
        with self.assertRaises(NativeAddressRefused):
            native9_from_source_seed((1, 0, 0, 0, 1, 0, 1, 0, 0))

    def test_refuses_bad_controls(self):
        with self.assertRaises(NativeAddressRefused):
            native9_from_source_seed((0, 0, 0, 0, 0, 0, 0, 0, 0), (12,))

    def test_cumulative_prefix_walk_matches_replay(self):
        seed = (1, 0, 0, 0, 1, -1, 0, 0, 0)
        controls = (4, 9, 2, 11)
        walked = iter_native_x369_addresses(seed, controls)
        state = seed
        for item, control in zip(walked, controls):
            state = advance_native9(state, control)
            self.assertEqual(item.native9, state)
            self.assertEqual(item.source_address, rank_native9(state))
        self.assertEqual([item.controls for item in walked], [controls[:i] for i in range(1, 5)])
        for prefix, item in enumerate(walked, 1):
            self.assertEqual(item.native9, native9_from_source_seed(seed, controls[:prefix]))


if __name__ == "__main__":
    unittest.main()
