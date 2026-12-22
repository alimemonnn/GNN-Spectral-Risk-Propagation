"""Reproduce the six-node spectral GCN and restart-propagation case study.

All data are synthetic and illustrative. No fraud classifier is trained here.
Run from the repository root:
    python -m src.reproduce
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# Node labels are 1-indexed in the manuscript.
EDGES = [(1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (4, 6), (5, 6)]
WEIGHTED_EDGES = {
    (1, 2): 40.0, (1, 3): 25.0, (2, 3): 30.0, (3, 4): 10.0,
    (4, 5): 35.0, (4, 6): 20.0, (5, 6): 45.0,
}
ALPHAS = (0.50, 0.70, 0.85, 0.95)


def build_graph():
    """Return A, D, L, A_tilde, D_tilde and symmetric-normalized A_hat."""
    n = 6
    A = np.zeros((n, n), dtype=float)
    for u, v in EDGES:
        A[u - 1, v - 1] = A[v - 1, u - 1] = 1.0
    degree = A.sum(axis=1)
    D = np.diag(degree)
    L = D - A
    A_tilde = A + np.eye(n)
    d_tilde = A_tilde.sum(axis=1)
    D_tilde = np.diag(d_tilde)
    inv_sqrt = np.diag(1.0 / np.sqrt(d_tilde))
    A_hat = inv_sqrt @ A_tilde @ inv_sqrt
    return A, D, L, A_tilde, D_tilde, A_hat


def gcn_two_layer(A_hat):
    """Fixed-weight two-layer GCN worked example from the manuscript."""
    X = np.zeros((6, 2), dtype=float)
    X[:3, 0] = 1.0
    X[3:, 1] = 1.0
    W = np.array([[1.0, -1.0], [0.5, 1.0]])
    H1 = np.maximum(A_hat @ X @ W, 0.0)
    H2 = np.maximum(A_hat @ H1 @ W, 0.0)
    return X, W, A_hat @ X, H1, H2


def weighted_transition():
    """Return W, incident strengths s, and column-stochastic P[i,j]=w(i,j)/s(j)."""
    W = np.zeros((6, 6), dtype=float)
    for (u, v), weight in WEIGHTED_EDGES.items():
        W[u - 1, v - 1] = W[v - 1, u - 1] = weight
    strengths = W.sum(axis=0)
    P = W / strengths[np.newaxis, :]
    return W, strengths, P


def stationary_restart(P, alpha, x0, tol=1e-14, max_iter=1_000_000):
    """Fixed point x=(1-alpha)x0 + alpha P x using iteration."""
    x = x0.copy()
    for iteration in range(max_iter):
        nxt = (1.0 - alpha) * x0 + alpha * (P @ x)
        if np.linalg.norm(nxt - x, ord=1) <= tol:
            return nxt, iteration + 1
        x = nxt
    raise RuntimeError(f"Restart iteration did not converge for alpha={alpha}")


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def make_figures(L, A_hat, contrast_rows, restart_rows):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install matplotlib to generate figures.") from exc

    FIGURES.mkdir(parents=True, exist_ok=True)
    eig_L = np.linalg.eigvalsh(L)
    eig_A = np.linalg.eigvalsh(A_hat)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].stem(range(1, 7), eig_L)
    axes[0].set(title="Graph Laplacian eigenvalues", xlabel="Ordered eigenvalue", ylabel="Value")
    axes[1].stem(range(1, 7), eig_A)
    axes[1].set(title="Normalized adjacency eigenvalues", xlabel="Ordered eigenvalue", ylabel="Value")
    fig.tight_layout()
    fig.savefig(FIGURES / "spectra.png", dpi=300)
    plt.close(fig)

    ks = [r[0] for r in contrast_rows]
    norms = [r[1] for r in contrast_rows]
    bounds = [r[2] for r in contrast_rows]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.semilogy(ks, norms, "o-", label="Computed contrast norm")
    ax.semilogy(ks, bounds, "--", label="Spectral upper bound")
    ax.set(xlabel="Propagation depth k", ylabel="L2 norm (log scale)",
           title="Linearized community-contrast decay")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "contrast_decay.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    nodes = np.arange(1, 7)
    width = 0.18
    for j, row in enumerate(restart_rows):
        ax.bar(nodes + (j - 1.5) * width, row[1:7], width, label=f"alpha={row[0]:.2f}")
    ax.set(xlabel="Node", ylabel="Stationary restart score",
           title="Restart-score sensitivity")
    ax.set_xticks(nodes)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "restart_sensitivity.png", dpi=300)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    A, D, L, A_tilde, D_tilde, A_hat = build_graph()

    assert np.allclose(A, A.T)
    assert np.allclose(L, L.T)
    assert np.allclose(L.sum(axis=1), 0.0)
    assert np.allclose(np.diag(D), [2, 2, 3, 3, 2, 2])
    assert np.allclose(np.diag(D_tilde), [3, 3, 4, 4, 3, 3])

    eig_L = np.linalg.eigvalsh(L)
    eig_A = np.linalg.eigvalsh(A_hat)
    assert np.allclose(eig_L, [0, (5-np.sqrt(17))/2, 3, 3, 3, (5+np.sqrt(17))/2])
    assert np.allclose(eig_A, [-0.1937, 0, 0, 1/6, 0.8604, 1], atol=5e-4)

    X, Wgcn, AX, H1, H2 = gcn_two_layer(A_hat)
    gcn_rows = []
    for i in range(6):
        gcn_rows.append([i + 1, *AX[i], *H1[i], *H2[i]])
    write_csv(RESULTS / "gcn_two_layer.csv",
              ["node", "agg_feature_1", "agg_feature_2", "layer1_feature_1",
               "layer1_feature_2", "layer2_feature_1", "layer2_feature_2"], gcn_rows)

    h0 = np.array([1, 1, 1, -1, -1, -1], dtype=float)
    eig_abs = np.sort(np.abs(eig_A))
    rho = eig_abs[-2]
    contrast_rows = []
    for k in [0, 1, 2, 3, 5, 10, 20]:
        hk = np.linalg.matrix_power(A_hat, k) @ h0
        contrast = float(np.mean(hk[:3]) - np.mean(hk[3:]))
        contrast_rows.append([k, np.linalg.norm(hk), np.linalg.norm(h0) * rho**k, contrast])
    write_csv(RESULTS / "spectral_decay.csv",
              ["k", "contrast_l2_norm", "spectral_bound", "community_contrast"],
              contrast_rows)

    W, strengths, P = weighted_transition()
    x0 = np.zeros(6)
    x0[0] = 1.0
    assert np.allclose(P.sum(axis=0), 1.0)
    restart_rows = []
    iteration_rows = []
    for alpha in ALPHAS:
        xstar, iterations = stationary_restart(P, alpha, x0)
        restart_rows.append([alpha, *xstar, xstar[0] / xstar[-1]])
        x = x0.copy()
        initial_error = np.linalg.norm(x - xstar, ord=1)
        for k in range(61):
            if k in [0, 1, 2, 5, 10, 20, 40, 60]:
                error = np.linalg.norm(x - xstar, ord=1)
                iteration_rows.append([alpha, k, error, (alpha**k) * initial_error])
            x = (1.0 - alpha) * x0 + alpha * (P @ x)
        assert np.isclose(xstar.sum(), 1.0)
    write_csv(RESULTS / "restart_stationary_scores.csv",
              ["alpha", *[f"node_{i}" for i in range(1, 7)], "node1_to_node6_ratio"],
              restart_rows)
    write_csv(RESULTS / "restart_iteration_errors.csv",
              ["alpha", "iteration", "l1_error", "contraction_bound"],
              iteration_rows)
    write_csv(RESULTS / "weighted_graph.csv",
              ["node", *[f"node_{i}" for i in range(1, 7)]],
              [[i + 1, *W[i]] for i in range(6)])
    write_csv(RESULTS / "incident_strengths.csv",
              ["node", "incident_strength"],
              [[i + 1, strengths[i]] for i in range(6)])

    make_figures(L, A_hat, contrast_rows, restart_rows)

    print("Graph degrees:", np.diag(D).astype(int).tolist())
    print("Laplacian eigenvalues:", np.round(eig_L, 6).tolist())
    print("Normalized adjacency eigenvalues:", np.round(eig_A, 6).tolist())
    print("Two-layer GCN output:\n", np.round(H2, 4))
    for row in restart_rows:
        print(f"alpha={row[0]:.2f}: scores={np.round(row[1:7], 7).tolist()}, "
              f"ratio={row[7]:.4f}:1")
    print("Reproducibility outputs written to results/.")


if __name__ == "__main__":
    main()
