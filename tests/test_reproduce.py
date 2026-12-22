import unittest
import numpy as np
from src.reproduce import build_graph, gcn_two_layer, weighted_transition, stationary_restart


class ReproductionTests(unittest.TestCase):
    def test_graph_matrices_and_spectrum(self):
        A, D, L, At, Dt, Ah = build_graph()
        self.assertTrue(np.allclose(A, A.T))
        self.assertTrue(np.allclose(L.sum(axis=1), 0))
        self.assertTrue(np.allclose(np.diag(D), [2, 2, 3, 3, 2, 2]))
        expected = [0, (5-np.sqrt(17))/2, 3, 3, 3, (5+np.sqrt(17))/2]
        self.assertTrue(np.allclose(np.linalg.eigvalsh(L), expected))

    def test_gcn_example(self):
        *_, Ah = build_graph()
        _, _, _, H1, H2 = gcn_two_layer(Ah)
        self.assertTrue(np.allclose(H1[0], [0.9553418, 0]))
        self.assertTrue(np.allclose(H2[0], [0.9118, 0], atol=1e-3))

    def test_restart_scores(self):
        _, _, P = weighted_transition()
        x0 = np.array([1., 0, 0, 0, 0, 0])
        x, _ = stationary_restart(P, .85, x0)
        expected = [0.35650429, 0.27436735, 0.22402870,
                    0.05759085, 0.04901249, 0.03849632]
        self.assertTrue(np.allclose(x, expected, atol=1e-7))
        self.assertAlmostEqual(x.sum(), 1.0, places=12)
        self.assertTrue(np.allclose(P.sum(axis=0), 1.0))


if __name__ == "__main__":
    unittest.main()
