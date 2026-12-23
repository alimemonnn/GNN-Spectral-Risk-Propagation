import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from controlled_experiment import (
    graph_matrices, full_six_state_stationary,
    exact_second_triangle_mass,
)


class ControlledExperimentTests(unittest.TestCase):
    def test_transition_matrix_is_column_stochastic(self):
        _, P = graph_matrices(0.7)
        np.testing.assert_allclose(P.sum(axis=0), np.ones(6), atol=1e-14)

    def test_full_six_state_matches_closed_form_grid(self):
        for alpha in (0.2, 0.5, 0.85, 0.95):
            for beta in (0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 100.0):
                x = full_six_state_stationary(alpha, beta)
                self.assertAlmostEqual(float(x[3:].sum()),
                                       exact_second_triangle_mass(alpha, beta),
                                       places=12)

    def test_probability_mass_and_nonnegativity(self):
        x = full_six_state_stationary(0.85, 1.7)
        self.assertAlmostEqual(float(x.sum()), 1.0, places=12)
        self.assertTrue(np.all(x >= -1e-14))

    def test_seed_breaks_node_level_equality(self):
        x = full_six_state_stationary(0.85, 1.0)
        self.assertGreater(abs(float(x[0] - x[1])), 1e-8)

    def test_formula_is_strictly_increasing_on_sample_grid(self):
        for alpha in (0.2, 0.5, 0.85, 0.95):
            values = [exact_second_triangle_mass(alpha, b)
                      for b in (0.01, 0.1, 0.5, 1, 2, 10, 100)]
            self.assertTrue(all(a < b for a, b in zip(values, values[1:])))

    def test_weak_and_strong_bridge_limits(self):
        alpha = 0.7
        weak = exact_second_triangle_mass(alpha, 1e-9)
        strong = exact_second_triangle_mass(alpha, 1e9)
        expected_strong = alpha**2 / (2 + alpha - alpha**2)
        self.assertLess(weak, 1e-8)
        self.assertAlmostEqual(strong, expected_strong, places=8)


if __name__ == "__main__":
    unittest.main()
