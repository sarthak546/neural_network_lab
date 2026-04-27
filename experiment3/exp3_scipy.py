# ============================================================
# EXPERIMENT 3: SciPy
# ============================================================
import numpy as np
from scipy import stats, optimize, integrate, linalg

print("=" * 55)
print("        EXPERIMENT 3: SciPy Basics")
print("=" * 55)

# ---- 1. Statistics ----
print("\n[1] Statistical Tests")
group1 = np.array([78, 85, 90, 88, 76])
group2 = np.array([92, 95, 88, 97, 91])
t_stat, p_value = stats.ttest_ind(group1, group2)
print(f"   Group1 mean: {np.mean(group1):.1f}  Group2 mean: {np.mean(group2):.1f}")
print(f"   t-statistic: {t_stat:.4f}")
print(f"   p-value:     {p_value:.4f}")
print(f"   Significant difference: {'Yes' if p_value < 0.05 else 'No'}")

# Normal distribution
print("\n[2] Normal Distribution")
mu, sigma = 0, 1
x_val = 1.5
print(f"   PDF at x={x_val}: {stats.norm.pdf(x_val, mu, sigma):.4f}")
print(f"   CDF at x={x_val}: {stats.norm.cdf(x_val, mu, sigma):.4f}")

# ---- 2. Optimization ----
print("\n[3] Optimization (minimize f(x) = x^2 - 4x + 4)")
def f(x):
    return x**2 - 4*x + 4

result = optimize.minimize_scalar(f)
print(f"   Minimum at x = {result.x:.4f}, f(x) = {result.fun:.4f}")

# Root finding
print("\n[4] Root Finding (f(x) = x^3 - x - 2)")
def g(x):
    return x**3 - x - 2

root = optimize.brentq(g, 1, 2)
print(f"   Root: x = {root:.6f}, g(x) = {g(root):.2e}")

# ---- 3. Linear Algebra ----
print("\n[5] Linear Algebra (Ax = b)")
A = np.array([[3, 1], [1, 2]], dtype=float)
b = np.array([9, 8], dtype=float)
x = linalg.solve(A, b)
print(f"   A =\n{A}")
print(f"   b = {b}")
print(f"   Solution x = {x}")
print(f"   Verify Ax = {A @ x}")

# Eigenvalues
eigvals, eigvecs = linalg.eig(A)
print(f"\n[6] Eigenvalues of A: {eigvals.real}")

# ---- 4. Integration ----
print("\n[7] Numerical Integration")
def h(x):
    return np.sin(x)

area, error = integrate.quad(h, 0, np.pi)
print(f"   ∫₀^π sin(x) dx = {area:.6f}  (expected: 2.000000)")

print("\n✔ Experiment 3 Complete.\n")
