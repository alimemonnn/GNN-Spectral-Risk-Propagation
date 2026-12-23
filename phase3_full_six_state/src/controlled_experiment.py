"""Compare the exact bridge-mass formula with the full six-state solver."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.50, 0.70, 0.85, 0.95)
BETAS = (0.10, 0.25, 0.50, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0)


def graph_matrices(beta: float) -> tuple[np.ndarray, np.ndarray]:
    if beta <= 0:
        raise ValueError("beta must be positive")
    A = np.zeros((6, 6), dtype=float)
    edges = ((0, 1, 1.0), (0, 2, 1.0), (1, 2, 1.0),
             (3, 4, 1.0), (3, 5, 1.0), (4, 5, 1.0), (2, 3, beta))
    for i, j, weight in edges:
        A[i, j] = A[j, i] = weight
    strengths = A.sum(axis=0)
    # P[i,j] is the probability of moving from source j to destination i.
    P = A / strengths[np.newaxis, :]
    return A, P


def full_six_state_stationary(alpha: float, beta: float) -> np.ndarray:
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    _, P = graph_matrices(beta)
    x0 = np.array([1., 0., 0., 0., 0., 0.])
    return np.linalg.solve(np.eye(6) - alpha * P, (1.0 - alpha) * x0)


def exact_second_triangle_mass(alpha: float, beta: float) -> float:
    if not 0 < alpha < 1 or beta <= 0:
        raise ValueError("require 0 < alpha < 1 and beta > 0")
    denominator = (4 + 2 * beta - 2 * alpha - 2 * alpha**2
                   + alpha * beta - alpha**2 * beta)
    return alpha**2 * beta / denominator


def run_experiment() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for alpha in ALPHAS:
        for beta in BETAS:
            x = full_six_state_stationary(alpha, beta)
            full_mass = float(x[3:].sum())
            formula_mass = exact_second_triangle_mass(alpha, beta)
            _, P = graph_matrices(beta)
            x0 = np.array([1., 0., 0., 0., 0., 0.])
            residual = np.linalg.norm(x - ((1-alpha)*x0 + alpha*P@x), ord=1)
            rows.append({
                "alpha": alpha,
                "beta": beta,
                "full_six_state_R2": full_mass,
                "closed_form_R2": formula_mass,
                "absolute_error": abs(full_mass - formula_mass),
                "fixed_point_residual_L1": float(residual),
                "total_mass": float(x.sum()),
                "node1_score": float(x[0]),
                "node2_score": float(x[1]),
            })
    out = ROOT / "results" / "six_state_vs_closed_form.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    results = run_experiment()
    max_error = max(r["absolute_error"] for r in results)
    max_residual = max(r["fixed_point_residual_L1"] for r in results)
    print(f"Configurations: {len(results)}")
    print(f"Maximum full-system/formula absolute error: {max_error:.3e}")
    print(f"Maximum fixed-point residual (L1): {max_residual:.3e}")
    print(f"CSV: {ROOT / 'results' / 'six_state_vs_closed_form.csv'}")
