import unittest
from pathlib import Path

from sprig import load_spec

SPEC_PATH = Path(__file__).parents[1] / "protocol.yml"


class ProtocolTests(unittest.TestCase):
    def test_protocol_matches_spec(self):
        spec = load_spec(SPEC_PATH)

        self.assertEqual(set(spec.operations), {"Start", "Stop"})
        self.assertEqual(set(spec.operations["Start"].errors), {"AlreadyRunning", "StartTimedOut"})
        self.assertEqual(set(spec.operations["Stop"].errors), {"NotRunning"})
        self.assertIn("ExperimentState", spec.channels)
        self.assertEqual(spec.channels["ExperimentState"].payload, "ExperimentState")
        self.assertTrue(spec.channels["ExperimentState"].retain_last)
        self.assertEqual(spec.endpoints.zmq.rpc, 5620)
        self.assertEqual(spec.endpoints.zmq.events, 5621)
        self.assertEqual(spec.endpoints.http.port, 5622)

    def test_generated_module_imports(self):
        from aind_behavior_dynamic_foraging.protocol import DynamicForagingProtocol

        self.assertTrue(hasattr(DynamicForagingProtocol, "start"))
        self.assertTrue(hasattr(DynamicForagingProtocol, "stop"))
        self.assertTrue(hasattr(DynamicForagingProtocol, "experiment_state"))

    def test_experiment_state_payload_round_trips(self):
        from aind_behavior_dynamic_foraging.protocol import ExperimentState

        state = ExperimentState(Running=True, HarpTimestamp=12.5)
        self.assertEqual(ExperimentState.model_validate_json(state.model_dump_json()), state)


if __name__ == "__main__":
    unittest.main()
