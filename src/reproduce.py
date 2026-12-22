import numpy as np

np.set_printoptions(precision=8, suppress=True)

# ============================================================
# 1. GRAPH CONSTRUCTION
# ============================================================

print("\n" + "=" * 65)
print("1. GRAPH STRUCTURE")
print("=" * 65)

n = 6

edges = [
    (1, 2), (1, 3), (2, 3),
    (3, 4),
    (4, 5), (4, 6), (5, 6)
]

A = np.zeros((n, n))

for u, v in edges:
    A[u - 1, v - 1] = 1
    A[v - 1, u - 1] = 1

I = np.eye(n)
A_hat = A + I

degree = np.sum(A, axis=1)
D = np.diag(degree)

aug_degree = np.sum(A_hat, axis=1)
D_hat = np.diag(aug_degree)

L = D - A

D_inv_sqrt = np.diag(1 / np.sqrt(aug_degree))
A_normalized = D_inv_sqrt @ A_hat @ D_inv_sqrt

print("Adjacency matrix A:\n", A)
print("\nDegree sequence:", degree)
print("Augmented degree sequence:", aug_degree)
print("\nGraph Laplacian L:\n", L)
print("\nNormalized adjacency matrix:\n", A_normalized)

print("\nLaplacian eigenvalues:")
print(np.linalg.eigvalsh(L))

print("\nNormalized adjacency eigenvalues:")
print(np.linalg.eigvalsh(A_normalized))

print("\nAlgebraic connectivity:")
print(np.linalg.eigvalsh(L)[1])

print("\nTrace of Laplacian:", np.trace(L))

# Number of spanning trees using Matrix-Tree Theorem
cofactor = L[:-1, :-1]
spanning_trees = round(np.linalg.det(cofactor))

print("Number of spanning trees:", spanning_trees)


# ============================================================
# 2. GCN FORWARD CALCULATION
# ============================================================

print("\n" + "=" * 65)
print("2. GCN FORWARD CALCULATION")
print("=" * 65)

# Nodes 1-3 have feature [1, 0]
# Nodes 4-6 have feature [0, 1]

X = np.array([
    [1, 0],
    [1, 0],
    [1, 0],
    [0, 1],
    [0, 1],
    [0, 1]
], dtype=float)

W = np.array([
    [1, -1],
    [0.5, 1]
], dtype=float)

def relu(x):
    return np.maximum(0, x)

H1 = relu(A_normalized @ X @ W)
H2 = relu(A_normalized @ H1 @ W)

print("Input feature matrix X:\n", X)
print("\nWeight matrix W:\n", W)
print("\nFirst-layer output H1:\n", H1)
print("\nSecond-layer output H2:\n", H2)

print("\nNOTE: This applies the same fixed W at both layers.")
print("If your manuscript uses different layer weights, tell me.")


# ============================================================
# 3. OVER-SMOOTHING ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("3. OVER-SMOOTHING ANALYSIS")
print("=" * 65)

h = np.array([1, 1, 1, -1, -1, -1], dtype=float)

initial_norm = np.linalg.norm(h)
eigenvalues_normalized = np.linalg.eigvalsh(A_normalized)

subdominant = np.sort(np.abs(eigenvalues_normalized))[-2]

print("Initial vector:", h)
print("Initial norm:", initial_norm)
print("Subdominant eigenvalue magnitude:", subdominant)

print("\nIteration | Actual norm | Spectral upper bound")

for k in [0, 1, 2, 3, 5, 10, 20]:
    hk = np.linalg.matrix_power(A_normalized, k) @ h
    actual_norm = np.linalg.norm(hk)
    bound = initial_norm * (subdominant ** k)

    print(
        f"{k:9d} | {actual_norm:.8f} | {bound:.8f}"
    )


# ============================================================
# 4. FINANCIAL RISK PROPAGATION
# ============================================================

print("\n" + "=" * 65)
print("4. FINANCIAL RISK PROPAGATION")
print("=" * 65)

weights = {
    (1, 2): 40,
    (1, 3): 25,
    (2, 3): 30,
    (3, 4): 10,
    (4, 5): 35,
    (4, 6): 20,
    (5, 6): 45
}

W_graph = np.zeros((n, n))

for (u, v), weight in weights.items():
    W_graph[u - 1, v - 1] = weight
    W_graph[v - 1, u - 1] = weight

strength = np.sum(W_graph, axis=0)

# Column-stochastic transition matrix
P = W_graph / strength[np.newaxis, :]

print("Weighted adjacency matrix:\n", W_graph)
print("\nIncident weight totals:", strength)
print("\nTransition matrix P:\n", P)

print("\nColumn sums of P:")
print(np.sum(P, axis=0))

alpha = 0.85

x0 = np.array([1, 0, 0, 0, 0, 0], dtype=float)

identity = np.eye(n)

# Exact stationary solution
x_star = (1 - alpha) * np.linalg.solve(
    identity - alpha * P,
    x0
)

print("\nRestart parameter alpha:", alpha)
print("Initial seed vector:", x0)
print("\nStationary propagation scores:")
for i, score in enumerate(x_star, start=1):
    print(f"Account {i}: {score:.10f}")

print("\nTotal score:", np.sum(x_star))

print(
    "Accounts 1-3 percentage:",
    np.sum(x_star[:3]) * 100
)

print(
    "Accounts 4-6 percentage:",
    np.sum(x_star[3:]) * 100
)


# ============================================================
# 5. CONVERGENCE ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("5. CONVERGENCE ANALYSIS")
print("=" * 65)

x = x0.copy()

print("Iteration | L1 error from stationary solution")

for k in range(61):

    if k in [0, 1, 2, 5, 10, 20, 40, 52, 60]:
        error = np.linalg.norm(x - x_star, ord=1)
        print(f"{k:9d} | {error:.12e}")

    x = (1 - alpha) * x0 + alpha * P @ x

# Condition number
condition_number = np.linalg.cond(
    identity - alpha * P,
    p=1
)

print("\nCondition number (1-norm):", condition_number)

# Spectral radius of P
p_eigenvalues = np.linalg.eigvals(P)
p_eigen_abs = np.sort(np.abs(p_eigenvalues))[::-1]

print("\nAbsolute eigenvalue magnitudes of P:")
print(p_eigen_abs)

print("\nApproximate alpha times second-largest magnitude:")
print(alpha * p_eigen_abs[1])


# ============================================================
# 6. SENSITIVITY ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("6. SENSITIVITY ANALYSIS")
print("=" * 65)

for a in [0.50, 0.70, 0.85, 0.95]:

    scores = (1 - a) * np.linalg.solve(
        identity - a * P,
        x0
    )

    ratio = scores[0] / scores[5]

    print(f"\nAlpha = {a:.2f}")
    for i, score in enumerate(scores, start=1):
        print(f"Account {i}: {score:.8f}")

    print("Account 1 / Account 6 ratio:", ratio)


# ============================================================
# 7. ILLUSTRATIVE THRESHOLD SCENARIOS
# ============================================================

print("\n" + "=" * 65)
print("7. ILLUSTRATIVE THRESHOLD SCENARIOS")
print("=" * 65)

threshold = 0.15

network_flags = np.where(x_star > threshold)[0] + 1
isolated_flags = np.where(x0 > threshold)[0] + 1

print("Threshold:", threshold)
print("Network flags:", network_flags)
print("Isolated seed flags:", isolated_flags)

# Scenario A: stipulated fraud ring {1, 2, 3}
# Scenario B: stipulated lone actor {1}

print("\nScenario A: Fraud ring {1, 2, 3}")
print("Isolated method flags:", [1])
print("Network method flags:", list(network_flags))
print("Ring exposure: 120 illustrative units")

print("\nScenario B: Lone actor {1}")
print("Isolated method flags:", [1])
print("Network method flags:", list(network_flags))
print("Lone-actor exposure: 50 illustrative units")

print("\nIMPORTANT:")
print("These are constructed scenarios, not real-world test results.")


# ============================================================
# 8. MATHEMATICAL CONSISTENCY CHECKS
# ============================================================

print("\n" + "=" * 65)
print("8. MATHEMATICAL CONSISTENCY CHECKS")
print("=" * 65)

print("A symmetric:", np.allclose(A, A.T))
print("L symmetric:", np.allclose(L, L.T))
print("L row sums zero:", np.allclose(np.sum(L, axis=1), 0))
print("P column-stochastic:", np.allclose(np.sum(P, axis=0), 1))
print("P nonnegative:", np.all(P >= 0))
print("Stationary scores nonnegative:", np.all(x_star >= 0))
print("Stationary scores sum to one:", np.isclose(np.sum(x_star), 1))

# Verify stationary equation
stationary_residual = (
    x_star - ((1 - alpha) * x0 + alpha * P @ x_star)
)

print(
    "Stationary equation residual:",
    np.linalg.norm(stationary_residual)
)

print("\n" + "=" * 65)
print("ALL CALCULATIONS COMPLETED")
print("=" * 65)