import unittest

from x369_native_source_address import (
    FIBRE,
    NativeAddressRefused,
    NativeX369Address,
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
        self.assertEqual(first[:3], (0, 1, 0))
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


if __name__ == "__main__":
    unittest.main()
