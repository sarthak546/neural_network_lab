# ============================================================
# EXPERIMENT 11: Hopfield Network
# ============================================================
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 55)
print("        EXPERIMENT 11: Hopfield Network")
print("=" * 55)

class HopfieldNetwork:
    """
    Hopfield Network for associative memory.
    Uses Hebbian learning rule.
    """
    def __init__(self, n_neurons):
        self.n = n_neurons
        self.W = np.zeros((n_neurons, n_neurons))

    def train(self, patterns):
        """Store patterns using Hebbian learning."""
        self.W = np.zeros((self.n, self.n))
        for p in patterns:
            p = np.array(p, dtype=float)
            self.W += np.outer(p, p)
        self.W /= self.n
        np.fill_diagonal(self.W, 0)   # No self-connections
        print(f"   Stored {len(patterns)} patterns ({self.n} neurons each)")

    def predict(self, x, max_iter=20):
        """Retrieve a pattern from a noisy input (async update)."""
        x = np.array(x, dtype=float).copy()
        for _ in range(max_iter):
            x_old = x.copy()
            for i in range(self.n):
                x[i] = 1 if np.dot(self.W[i], x) >= 0 else -1
            if np.array_equal(x, x_old):   # Converged
                break
        return x

    def energy(self, x):
        """Compute network energy (should decrease during recall)."""
        return -0.5 * x @ self.W @ x

def add_noise(pattern, noise_level=0.2):
    """Flip a fraction of bits in the pattern."""
    noisy = pattern.copy()
    n_flip = int(noise_level * len(pattern))
    flip_idx = np.random.choice(len(pattern), n_flip, replace=False)
    noisy[flip_idx] *= -1
    return noisy

def pattern_to_image(pattern, rows, cols):
    return pattern.reshape(rows, cols)

# ---- Define 5x5 pixel patterns ----
rows, cols = 5, 5
n_neurons  = rows * cols

# Letters A, B, C as 5x5 binary
raw_A = [[-1, 1, 1, 1,-1],
         [ 1,-1,-1,-1, 1],
         [ 1, 1, 1, 1, 1],
         [ 1,-1,-1,-1, 1],
         [ 1,-1,-1,-1, 1]]

raw_B = [[ 1, 1, 1,-1,-1],
         [ 1,-1,-1, 1,-1],
         [ 1, 1, 1,-1,-1],
         [ 1,-1,-1, 1,-1],
         [ 1, 1, 1,-1,-1]]

raw_C = [[-1, 1, 1, 1,-1],
         [ 1,-1,-1,-1,-1],
         [ 1,-1,-1,-1,-1],
         [ 1,-1,-1,-1,-1],
         [-1, 1, 1, 1,-1]]

pattern_A = np.array(raw_A).flatten()
pattern_B = np.array(raw_B).flatten()
pattern_C = np.array(raw_C).flatten()
patterns  = [pattern_A, pattern_B, pattern_C]
names     = ['A', 'B', 'C']

# ---- Train ----
hop = HopfieldNetwork(n_neurons)
hop.train(patterns)

# ---- Recall with noisy inputs ----
np.random.seed(7)
print("\n   Recall Results:")
print("   Pattern | Noise | Correct Match | Energy In → Out")
print("   --------|-------|---------------|----------------")

results = []
for pat, name in zip(patterns, names):
    for noise in [0.1, 0.2, 0.3]:
        noisy  = add_noise(pat, noise_level=noise)
        recall = hop.predict(noisy)
        E_in   = hop.energy(noisy)
        E_out  = hop.energy(recall)
        match  = any(np.array_equal(recall, p) for p in patterns)
        if match:
            matched_name = names[[np.array_equal(recall, p) for p in patterns].index(True)]
        else:
            matched_name = '?'
        ok = f"Yes ({matched_name})" if match else "No"
        print(f"   {name:^7} | {noise:.0%}  | {ok:<13} | {E_in:+.1f} → {E_out:+.1f}")
        results.append((name, noise, noisy, recall, pat, ok))

# ---- Energy over iterations ----
print("\n   Energy Decay (Pattern A, 30% noise):")
np.random.seed(7)
noisy_A = add_noise(pattern_A, 0.3)
x = noisy_A.copy()
energies = [hop.energy(x)]
for _ in range(10):
    x_old = x.copy()
    for i in range(n_neurons):
        x[i] = 1 if np.dot(hop.W[i], x) >= 0 else -1
    energies.append(hop.energy(x))
    if np.array_equal(x, x_old): break
for i, e in enumerate(energies):
    print(f"   Step {i}: E = {e:+.2f}")

# ---- Plot ----
# Layout: 3 rows x 8 cols: [Original | Noisy10 | Recall10 | Noisy20 | Recall20 | Noisy30 | Recall30 | (energy row0)]
fig, axes = plt.subplots(3, 7, figsize=(20, 9))
fig.suptitle('Experiment 11: Hopfield Network — Associative Memory', fontsize=14, fontweight='bold')

noise_levels = [0.1, 0.2, 0.3]

for r, (pat, name) in enumerate(zip(patterns, names)):
    axes[r, 0].imshow(pattern_to_image(pat, rows, cols), cmap='gray_r', vmin=-1, vmax=1)
    axes[r, 0].set_title(f"Stored: {name}", fontweight='bold')
    axes[r, 0].axis('off')

    np.random.seed(7 + r)
    for c_idx, noise in enumerate(noise_levels):
        noisy  = add_noise(pat, noise_level=noise)
        recall = hop.predict(noisy)
        match  = any(np.array_equal(recall, p) for p in patterns)
        col_noisy  = 1 + c_idx * 2
        col_recall = 2 + c_idx * 2
        axes[r, col_noisy].imshow(pattern_to_image(noisy, rows, cols), cmap='gray_r', vmin=-1, vmax=1)
        axes[r, col_noisy].set_title(f"Noisy {int(noise*100)}%", color='orange', fontsize=9)
        axes[r, col_noisy].axis('off')
        axes[r, col_recall].imshow(pattern_to_image(recall, rows, cols), cmap='gray_r', vmin=-1, vmax=1)
        color = 'green' if match else 'red'
        axes[r, col_recall].set_title(f"Recall {'✓' if match else '✗'}", color=color, fontsize=9)
        axes[r, col_recall].axis('off')

# Energy decay in last column, first row
axes[0, 6].plot(energies, 'b-o', linewidth=2, markersize=5)
axes[0, 6].set_title('Energy Decay\n(A,30% noise)', fontsize=9, fontweight='bold')
axes[0, 6].set_xlabel('Step'); axes[0, 6].set_ylabel('Energy'); axes[0, 6].grid(True, alpha=0.3)
for r in [1, 2]:
    axes[r, 6].axis('off')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp11_hopfield.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n   Saved: exp11_hopfield.png")
print("✔ Experiment 11 Complete.\n")
