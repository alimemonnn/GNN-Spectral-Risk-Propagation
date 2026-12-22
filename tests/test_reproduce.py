
import unittest
import numpy as np

from src.reproduce import (
    build_graph,
    gcn_two_layer,
    weighted_transition,
    stationary_restart,
)


class ReproductionTests(unittest.TestCase):

    def test_graph_matrices_and_spectrum(self):
        A, D, L, At, Dt, Ah = build_graph()

        self.assertTrue(np.allclose(A, A.T))
        self.assertTrue(np.allclose(L, L.T))
        self.assertTrue(np.allclose(L.sum(axis=1), 0))
        self.assertTrue(np.allclose(np.diag(D), [2, 2, 3, 3, 2, 2]))

        expected = [
            0, (5 - np.sqrt(17)) / 2,
            3, 3, 3, (5 + np.sqrt(17)) / 2
        ]
        self.assertTrue(np.allclose(np.linalg.eigvalsh(L), expected))

    def test_gcn_example(self):
        *_, Ah = build_graph()
        _, _, _, H1, H2 = gcn_two_layer(Ah)

        self.assertTrue(np.allclose(H1[0], [0.9553418, 0]))
        self.assertTrue(np.allclose(H2[0], [0.91181438, 0]))

    def test_transition_matrix(self):
        _, strengths, P = weighted_transition()

        self.assertTrue(np.all(strengths > 0))
        self.assertTrue(np.all(P >= 0))
        self.assertTrue(np.allclose(P.sum(axis=0), 1.0))

    def test_restart_scores(self):
        _, _, P = weighted_transition()
        x0 = np.array([1., 0, 0, 0, 0, 0])

        expected = {
            0.50: [0.59422545, 0.22035788, 0.16258352,
                   0.01416805, 0.00506178, 0.00360332],
            0.70: [0.46246895, 0.26633793, 0.20775403,
                   0.03103086, 0.01845715, 0.01395107],
            0.85: [0.35650429, 0.27436735, 0.22402870,
                   0.05759085, 0.04901249, 0.03849632],
            0.95: [0.25456347, 0.23876169, 0.20512625,
                   0.10196490, 0.11064998, 0.08893371],
        }

        for alpha, expected_scores in expected.items():
            with self.subTest(alpha=alpha):
                x, iterations = stationary_restart(P, alpha, x0)

                self.assertTrue(np.allclose(
                    x, expected_scores, atol=1e-7
                ))
                self.assertTrue(np.all(x >= 0))
                self.assertAlmostEqual(x.sum(), 1.0, places=12)
                self.assertGreater(iterations, 0)

                residual = (1 - alpha) * x0 + alpha * (P @ x) - x
                self.assertLess(np.linalg.norm(residual, ord=1), 1e-12)


if __name__ == "__main__":
    unittest.main()
