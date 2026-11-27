import unittest
from benchmark import Ledger, Portal, Sensor, create_layout, execute, vertical_phase


class BenchmarkTest(unittest.TestCase):
    def test_aperture_seen_is_not_entered(self):
        gate = Portal((((1, 0), (2, 0)), ((1, 1), (2, 1))), (1, 0))
        ledger = Ledger(3)
        ledger.observe([gate])
        ledger.advance((0, 0), (1, 0))
        self.assertEqual(ledger.visited, set())
        ledger.advance((1, 0), (2, 0))
        ledger.advance((2, 0), (3, 0))
        self.assertEqual(ledger.visited, set())
        ledger.advance((3, 0), (4, 0))
        self.assertEqual(ledger.visited, {gate.key})

    def test_traversal_returns_to_its_own_start(self):
        scenario = create_layout("shallow", 1)
        sensor = Sensor(scenario, 9)
        r = execute("shallow", 1, "near_entry", sensor=sensor)
        self.assertTrue(r["success"])
        self.assertEqual(tuple(r["path"][-1]), scenario.home)
        self.assertTrue(r["touchdown"]["ground_contact"])
        self.assertEqual(r["home_dwell_s"], 3.0)

    def test_budget_never_infers_landing(self):
        r = execute("staggered", 13, "gain_entry", budget=1)
        self.assertEqual(r["status"], "budget_exhausted")
        self.assertFalse(r["trajectory_home"])
        self.assertIsNone(r["touchdown"])

    def test_vertical_tracking_has_contact_and_nonzero_time(self):
        a = vertical_phase(0.0, 1.35)
        b = vertical_phase(a["height_m"], 0.0)
        self.assertAlmostEqual(a["height_m"], 1.35, delta=0.025)
        self.assertFalse(a["ground_contact"])
        self.assertGreater(b["duration_s"], 1.0)
        self.assertTrue(b["ground_contact"])
        self.assertEqual(b["height_m"], 0.0)


if __name__ == "__main__":
    unittest.main()
