# ============================================================
# EXPERIMENT 6: XOR Problem
# ============================================================
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 55)
print("        EXPERIMENT 6: XOR Problem")
print("=" * 55)

# ---- Show Perceptron FAILS on XOR ----
print("\n[1] Why Perceptron FAILS on XOR")
print("   XOR is NOT linearly separable.")
X_xor = np.array([[0,0],[0,1],[1,0],[1,1]])
y_xor = np.array([0, 1, 1, 0])

class Perceptron:
    def __init__(self, lr=0.1, epochs=100):
        self.lr, self.epochs = lr, epochs
        self.w, self.b = None, None
    def step(self, z): return 1 if z >= 0 else 0
    def fit(self, X, y):
        self.w = np.zeros(X.shape[1]); self.b = 0
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                yh = self.step(np.dot(xi, self.w) + self.b)
                u  = self.lr * (yi - yh)
                self.w += u * xi; self.b += u
    def predict(self, X):
        return np.array([self.step(np.dot(x, self.w) + self.b) for x in X])

p = Perceptron()
p.fit(X_xor, y_xor)
preds = p.predict(X_xor)
print("   Input  | Target | Perceptron")
print("   -------|--------|----------")
for xi, t, pr in zip(X_xor, y_xor, preds):
    ok = '✓' if t == pr else '✗'
    print(f"   {xi}  |   {t}    |    {pr}   {ok}")
print(f"   Accuracy: {np.mean(preds == y_xor)*100:.0f}%  ← Cannot solve XOR!")

# ---- MLP with backprop solves XOR ----
print("\n[2] MLP (2 hidden neurons) SOLVES XOR")

np.random.seed(0)
def sigmoid(z):    return 1 / (1 + np.exp(-z))
def sigmoid_d(z):  return sigmoid(z) * (1 - sigmoid(z))

# Architecture: 2 → 2 → 1
W1 = np.random.randn(2, 2) * 0.5
b1 = np.zeros((1, 2))
W2 = np.random.randn(2, 1) * 0.5
b2 = np.zeros((1, 1))
lr = 0.5
losses = []

for epoch in range(10001):
    # Forward
    z1 = X_xor @ W1 + b1;  a1 = sigmoid(z1)
    z2 = a1   @ W2 + b2;   a2 = sigmoid(z2)
    # Loss (MSE)
    loss = np.mean((y_xor.reshape(-1,1) - a2)**2)
    if epoch % 2000 == 0: losses.append((epoch, loss))
    # Backward
    dL_a2 = -2*(y_xor.reshape(-1,1) - a2)/len(X_xor)
    dL_z2 = dL_a2 * sigmoid_d(z2)
    dW2   = a1.T @ dL_z2
    db2   = np.sum(dL_z2, axis=0, keepdims=True)
    dL_a1 = dL_z2 @ W2.T
    dL_z1 = dL_a1 * sigmoid_d(z1)
    dW1   = X_xor.T @ dL_z1
    db1   = np.sum(dL_z1, axis=0, keepdims=True)
    # Update
    W2 -= lr * dW2;  b2 -= lr * db2
    W1 -= lr * dW1;  b1 -= lr * db1

print("\n   Epoch   |   Loss")
print("   --------|--------")
for ep, ls in losses:
    print(f"   {ep:6d}  |  {ls:.6f}")

z1 = X_xor @ W1 + b1;  a1 = sigmoid(z1)
z2 = a1   @ W2 + b2;   a2 = sigmoid(z2)
preds_mlp = (a2 >= 0.5).astype(int).flatten()
print("\n   Input  | Target | MLP Output | Rounded")
print("   -------|--------|------------|--------")
for xi, t, raw, pr in zip(X_xor, y_xor, a2.flatten(), preds_mlp):
    print(f"   {xi}  |   {t}    |   {raw:.4f}   |   {pr}")
print(f"   Accuracy: {np.mean(preds_mlp == y_xor)*100:.0f}%  ← XOR Solved!")

# ---- Plot ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Experiment 6: XOR Problem', fontsize=14, fontweight='bold')

def plot_xor(ax, X, y, title):
    colors = ['red' if yi == 0 else 'blue' for yi in y]
    labels = ['(0,0)','(0,1)','(1,0)','(1,1)']
    for xi, c, lbl in zip(X, colors, labels):
        ax.scatter(*xi, color=c, s=300, zorder=3)
        ax.annotate(lbl, xi, textcoords='offset points', xytext=(8,5), fontsize=10)
    ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.5,1.5)
    ax.set_title(title); ax.grid(True, alpha=0.3)
    ax.set_xlabel('x1'); ax.set_ylabel('x2')
    ax.legend(handles=[
        plt.scatter([],[], color='blue', label='XOR=1'),
        plt.scatter([],[], color='red',  label='XOR=0')], loc='upper right')

plot_xor(axes[0], X_xor, y_xor, 'XOR: Not Linearly Separable')

# Decision boundary of MLP
xx, yy = np.meshgrid(np.linspace(-0.5,1.5,200), np.linspace(-0.5,1.5,200))
grid = np.c_[xx.ravel(), yy.ravel()]
z1g = grid @ W1 + b1;  a1g = sigmoid(z1g)
z2g = a1g  @ W2 + b2;  a2g = sigmoid(z2g).reshape(xx.shape)
axes[1].contourf(xx, yy, a2g, levels=50, cmap='RdBu', alpha=0.6)
axes[1].contour(xx, yy, a2g, levels=[0.5], colors='k', linewidths=2)
for xi, yi in zip(X_xor, y_xor):
    axes[1].scatter(*xi, color='blue' if yi==1 else 'red', s=300, zorder=3)
axes[1].set_title('MLP Decision Boundary')
axes[1].set_xlabel('x1'); axes[1].set_ylabel('x2')

# Plot loss
ep_list = [e for e,_ in losses]
ls_list = [l for _,l in losses]
axes[2].plot(ep_list, ls_list, 'b-o', linewidth=2)
axes[2].set_title('Training Loss'); axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('MSE Loss'); axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp6_xor.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n   Saved: exp6_xor.png")
print("✔ Experiment 6 Complete.\n")
