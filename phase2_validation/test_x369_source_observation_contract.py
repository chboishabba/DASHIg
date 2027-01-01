import unittest

from x369_application_runtime import Phase
from x369_source_observation_contract import (
    MissingSourceAddress,
    MissingSourceInterpreter,
    SourceObservationAdapter,
    SourcePortError,
)
from x369_native_source_address import rank_native9


def complete_record(source_address=None):
    native9 = (-1, 0, 1, 0, 1, -1, 1, 0, -1)
    return {
        "source_address": rank_native9(native9) if source_address is None else source_address,
        "native9": native9,
        "source13": native9 + (0, 1, -1, 0),
        "native_slots": (0, 1, 2, 3, 4, 5, 6, 7, 8),
        "indices": {
            "history": 1,
            "physical_time": 2,
            "refinement": 3,
            "frobenius": 4,
            "version": 5,
        },
    }


class SourceObservationContractTests(unittest.TestCase):
    def test_semantic_six_coordinates_are_not_an_address(self):
        record = {
            "semantic_coordinates": (0.1, -0.2, 0.3, 0.4, -0.5, 0.6),
            "native9": complete_record()["native9"],
            "source13": complete_record()["source13"],
            "native_slots": complete_record()["native_slots"],
            "indices": complete_record()["indices"],
        }
        with self.assertRaises(MissingSourceAddress):
            SourceObservationAdapter.from_record(record, target=1)

    def test_complete_source_packet_adapts_exactly(self):
        observation = SourceObservationAdapter.from_record(
            complete_record(), target=-1, phase=Phase.ZETA
        )
        self.assertEqual(observation.source_address, rank_native9(complete_record()["native9"]))
        self.assertEqual(observation.target, -1)
        self.assertEqual(observation.phase, Phase.ZETA)

    def test_address_range_is_closed(self):
        for address in (-1, 3**9):
            with self.subTest(address=address):
                with self.assertRaises(SourcePortError):
                    SourceObservationAdapter.from_record(
                        complete_record(address), target=0
                    )

    def test_missing_interpreter_fails_closed(self):
        with self.assertRaises(MissingSourceInterpreter):
            SourceObservationAdapter.from_interpreter(None, b"history", target=0)
        report = SourceObservationAdapter.admission_report(None)
        self.assertFalse(report["admitted"])
        self.assertEqual(report["status"], "missing_original_source_interpreter")
        self.assertTrue(report["no_semantic_six_to_address_adapter"])

    def test_interpreter_must_supply_source_owned_packet(self):
        class SixCoordinateDecoder:
            def decode_history(self, history):
                return {"semantic_coordinates": (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)}

        with self.assertRaises(MissingSourceAddress):
            SourceObservationAdapter.from_interpreter(
                SixCoordinateDecoder(), b"history", target=0
            )


if __name__ == "__main__":
    unittest.main()
