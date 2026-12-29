import unittest

from x369_application_runtime import (
    ActionTables, CarrierLayout, CarrierState, Phase, Renderer, c3_cancel,
    c3_mul, pack_trits, unpack_trits,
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


if __name__ == "__main__":
  unittest.main()
