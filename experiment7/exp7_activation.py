# ============================================================
# EXPERIMENT 7: Activation Functions
# ============================================================
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 55)
print("        EXPERIMENT 7: Activation Functions")
print("=" * 55)

x = np.linspace(-6, 6, 500)

# ---- Define functions & derivatives ----
activations = {
    'Step':          (lambda z: np.where(z >= 0, 1.0, 0.0),
                      lambda z: np.zeros_like(z)),
    'Sigmoid':       (lambda z: 1/(1+np.exp(-z)),
                      lambda z: (1/(1+np.exp(-z)))*(1-1/(1+np.exp(-z)))),
    'Tanh':          (lambda z: np.tanh(z),
                      lambda z: 1 - np.tanh(z)**2),
    'ReLU':          (lambda z: np.maximum(0, z),
                      lambda z: np.where(z > 0, 1.0, 0.0)),
    'Leaky ReLU':    (lambda z: np.where(z > 0, z, 0.01*z),
                      lambda z: np.where(z > 0, 1.0, 0.01)),
    'ELU':           (lambda z: np.where(z > 0, z, 1.0*(np.exp(z)-1)),
                      lambda z: np.where(z > 0, 1.0, 1.0*np.exp(z))),
    'Swish':         (lambda z: z/(1+np.exp(-z)),
                      lambda z: (1+np.exp(-z)+z*np.exp(-z))/(1+np.exp(-z))**2),
    'Softplus':      (lambda z: np.log(1 + np.exp(z)),
                      lambda z: 1/(1+np.exp(-z))),
}

# ---- Print values at key points ----
print("\n   Function    |  f(-2)  |  f(0)   |  f(2)")
print("   --------------|---------|---------|--------")
for name, (f, _) in activations.items():
    print(f"   {name:<14}| {f(np.array([-2.0]))[0]:+.4f} | {f(np.array([0.0]))[0]:+.4f} | {f(np.array([2.0]))[0]:+.4f}")

# ---- Softmax (separate) ----
print("\n[Softmax]")
z_vec = np.array([2.0, 1.0, 0.1])
exp_z = np.exp(z_vec - np.max(z_vec))
softmax_out = exp_z / exp_z.sum()
print(f"   Input:  {z_vec}")
print(f"   Output: {np.round(softmax_out, 4)}  (sum={softmax_out.sum():.4f})")

# ---- Plot ----
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle('Experiment 7: Activation Functions', fontsize=14, fontweight='bold')
axes = axes.flatten()
colors = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f']

for idx, (name, (f, df)) in enumerate(activations.items()):
    ax = axes[idx]
    ax.plot(x, f(x),  color=colors[idx], linewidth=2.5, label='f(x)')
    ax.plot(x, df(x), color=colors[idx], linewidth=1.5, linestyle='--',
            alpha=0.7, label="f'(x)")
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_title(name, fontweight='bold')
    ax.set_xlim(-6, 6)
    ax.set_ylim(-1.5, 2.5)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('x')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp7_activation.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n   Saved: exp7_activation.png")
print("✔ Experiment 7 Complete.\n")
