# ============================================================
# EXPERIMENT 1: NumPy
# ============================================================
import numpy as np

print("=" * 55)
print("        EXPERIMENT 1: NumPy Basics")
print("=" * 55)

# Array creation
a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])
print("\n[1] Array Creation")
print("   a =", a)
print("   b =", b)

# Arithmetic
print("\n[2] Arithmetic Operations")
print("   a + b =", a + b)
print("   a * b =", a * b)
print("   a ** 2 =", a ** 2)

# 2D Array / Matrix
print("\n[3] 2D Array (Matrix)")
mat = np.array([[1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]])
print(mat)
print("   Shape:", mat.shape)
print("   Transpose:\n", mat.T)

# Matrix multiplication
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print("\n[4] Matrix Multiplication (A @ B):\n", A @ B)

# Statistical functions
data = np.random.randint(1, 100, size=10)
print("\n[5] Statistics")
print("   Data:", data)
print("   Mean:", np.mean(data))
print("   Std Dev:", round(np.std(data), 2))
print("   Min:", np.min(data), " Max:", np.max(data))

# Indexing & Slicing
print("\n[6] Slicing")
print("   mat[0, :]  =", mat[0, :])    # First row
print("   mat[:, 1]  =", mat[:, 1])    # Second column
print("   mat[1:, 1:] =\n", mat[1:, 1:])

# Reshape & Flatten
print("\n[7] Reshape & Flatten")
x = np.arange(12)
print("   Original:", x)
print("   Reshaped (3x4):\n", x.reshape(3, 4))
print("   Flattened:", x.reshape(3, 4).flatten())

# Broadcasting
print("\n[8] Broadcasting")
arr = np.array([[1, 2, 3], [4, 5, 6]])
scalar = 10
print("   arr + 10:\n", arr + scalar)

print("\n✔ Experiment 1 Complete.\n")
