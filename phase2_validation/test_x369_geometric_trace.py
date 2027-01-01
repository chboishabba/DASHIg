import json
import tempfile
import unittest
from pathlib import Path

from x369_geometric_trace import SCHEMA_VERSION, TraceStore, replay_cpu


class GeometricTraceTests(unittest.TestCase):
    def test_cpu_replay_round_trips_through_duckdb(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "trace.duckdb"
            store = TraceStore(db)
            try:
                result = replay_cpu(store, run_id="integration-trace")
                view = store.view(result.run_id)
            finally:
                store.close()
            self.assertEqual(view["schema"], SCHEMA_VERSION)
            self.assertEqual(len(view["trace"]), 4)
            self.assertEqual(view["run"]["source_kind"], "cpu_resident_learner_replay")
            self.assertTrue(view["trace"][0]["changed"])
            self.assertTrue(any(event["event_type"] == "eliminated" for event in view["rule_events"]))
            self.assertTrue(all(step["readout_status"] == "signed_trit_oracle" for step in view["trace"]))


if __name__ == "__main__":
    unittest.main()
