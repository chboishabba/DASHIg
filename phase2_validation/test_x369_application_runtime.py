import unittest

from x369_application_runtime import (
    ActionTables, CandidateRule, CarrierLayout, CarrierState, Observation,
    Phase, Renderer, ResidentLearner, c3_cancel, c3_mul, pack_trits,
    unpack_trits,
)


class RuntimeTests(unittest.TestCase):
  def test_correct_fine_coarse_dimension(self):
    layout = CarrierLayout()
    layout.validate()
    self.assertEqual((layout.fine_dim, layout.coarse_dim, layout.total_dim), (196830, 54, 196884))


  def test_swar_roundtrip(self):
    values = [-1, 0, 1] * 17
    self.assertEqual(unpack_trits(pack_trits(values), len(values)), values)


  def test_c3_phase_laws(self):
    self.assertEqual(c3_mul(Phase.ONE, Phase.ZETA), Phase.ZETA)
    self.assertEqual(c3_mul(Phase.ZETA, Phase.ZETA), Phase.ZETA2)
    self.assertEqual(c3_cancel((Phase.ONE, Phase.ZETA, Phase.ZETA2)), Phase.ZERO)


  def test_pull_preserves_carrier_shape(self):
    state = CarrierState.seeded()
    pulled = state.pull(ActionTables())
    self.assertEqual(len(pulled.values), 196884)
    self.assertTrue(set(pulled.values) <= {-1, 0, 1})


  def test_renderer_has_phase_output(self):
    value, phase = Renderer().sample(CarrierState.seeded(), 2, 7)
    self.assertIn(value, {-1, 0, 1})
    self.assertIsInstance(phase, Phase)

  def test_resident_learner_eliminates_and_promotes(self):
    candidates = [
      CandidateRule(0, 0, 1),
      CandidateRule(1, 1, -1),
    ]
    learner = ResidentLearner(candidates)
    state = CarrierState.seeded()
    observation = Observation(0, -1, Phase.ONE)
    state = learner.acquire(state, [observation])
    self.assertEqual(len(learner.active_rules()), 1)
    self.assertTrue(learner.status()["promoted"])
    self.assertEqual(len(state.values), 196884)

  def test_native_x369_address_path_rejects_misaligned_streams(self):
    learner = ResidentLearner([CandidateRule(0, 0, 1)])
    with self.assertRaises(ValueError):
      learner.acquire_native_x369(
        CarrierState.seeded(),
        (0, 0, 0, 0, 0, 0, 0, 0, 0),
        [0, 1],
        [-1],
      )

  def test_native_x369_address_path_promotes_from_cumulative_prefixes(self):
    learner = ResidentLearner([CandidateRule(0, 0, 1)])
    state = learner.acquire_native_x369(
      CarrierState.seeded(),
      (0, 0, 0, 0, 0, 0, 0, 0, 0),
      [0, 1],
      [-1, 0],
    )
    self.assertEqual(len(state.values), 196884)
    self.assertEqual(learner.status()["observation_count"], 2)


if __name__ == "__main__":
  unittest.main()
