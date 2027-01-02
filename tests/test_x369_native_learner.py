import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_validation"))

from x369_application_runtime import CarrierState, CandidateRule, Phase, ResidentLearner
from x369_native_learner_trace import run_native9_trace
from x369_native_source_address import rank_native9, unrank_native9


class Native9LearnerTests(unittest.TestCase):
    def test_rank_roundtrip_is_exact(self):
        native9 = (1, 0, -1, 1, -1, 0, 0, 1, -1)
        address = rank_native9(native9)
        self.assertGreaterEqual(address, 0)
        self.assertLess(address, 3**9)
        self.assertEqual(unrank_native9(address), native9)

    def test_native9_trace_reaches_resident_learner(self):
        seed9 = (1, 0, -1, 0, 1, 0, 0, 0, 0)
        controls = (0,)
        address = __import__("x369_native_source_address", fromlist=["iter_native_x369_addresses"]).iter_native_x369_addresses(seed9, controls)[0]
        candidate = CandidateRule(address.source_address, 0, 1)
        learner = ResidentLearner([candidate])
        state = CarrierState.seeded()
        target = learner._candidate_output(state.pull(learner.actions), candidate, Phase.ONE)

        rows = run_native9_trace(
            run_id="native9-test",
            sequence_id="s0",
            learner=learner,
            state=state,
            seed9=seed9,
            controls=controls,
            targets=(target,),
            phases=(Phase.ONE,),
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].native9, address.native9)
        self.assertEqual(rows[0].source_address, address.source_address)
        self.assertEqual(rows[0].candidate_count_after, 1)
        self.assertTrue(rows[0].promoted)
        self.assertNotEqual(rows[0].carrier_before_hash, rows[0].carrier_after_hash)

    def test_wrong_source_cannot_survive_matching_output(self):
        seed9 = (1, 0, -1, 0, 1, 0, 0, 0, 0)
        controls = (0,)
        address = __import__("x369_native_source_address", fromlist=["iter_native_x369_addresses"]).iter_native_x369_addresses(seed9, controls)[0]
        candidate = CandidateRule((address.source_address + 1) % (3**9), 0, 1)
        learner = ResidentLearner([candidate])
        state = CarrierState.seeded()
        target = learner._candidate_output(state.pull(learner.actions), candidate, Phase.ONE)
        with self.assertRaises(ValueError):
            run_native9_trace(
                run_id="native9-wrong-source",
                sequence_id="s0",
                learner=learner,
                state=state,
                seed9=seed9,
                controls=controls,
                targets=(target,),
                phases=(Phase.ONE,),
            )
        self.assertFalse(learner.live[0])
        self.assertEqual(learner.residual_credit[0], 1)


if __name__ == "__main__":
    unittest.main()
