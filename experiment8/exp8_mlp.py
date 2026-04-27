# ============================================================
# EXPERIMENT 8: Multi-Layer Perceptron (MLP)
# ============================================================
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

print("=" * 55)
print("        EXPERIMENT 8: MLP (from scratch)")
print("=" * 55)

# ---- Activation & helpers ----
def sigmoid(z):       return 1 / (1 + np.exp(-z))
def sigmoid_d(z):     return sigmoid(z) * (1 - sigmoid(z))
def relu(z):          return np.maximum(0, z)
def relu_d(z):        return (z > 0).astype(float)
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

class MLP:
    """Fully connected MLP with configurable layers."""
    def __init__(self, layer_sizes, lr=0.01, epochs=1000):
        self.layers = layer_sizes
        self.lr     = lr
        self.epochs = epochs
        self.W = []; self.b = []; self.losses = []
        np.random.seed(42)
        for i in range(len(layer_sizes) - 1):
            self.W.append(np.random.randn(layer_sizes[i], layer_sizes[i+1]) * 0.5)
            self.b.append(np.zeros((1, layer_sizes[i+1])))

    def forward(self, X):
        self.a = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.a[-1] @ W + b
            act = sigmoid(z) if i < len(self.W)-1 else sigmoid(z)
            self.a.append(act)
        return self.a[-1]

    def backward(self, X, y):
        m  = len(X)
        y  = y.reshape(-1, 1)
        dz = self.a[-1] - y
        for i in range(len(self.W)-1, -1, -1):
            dW = self.a[i].T @ dz / m
            db = np.sum(dz, axis=0, keepdims=True) / m
            if i > 0:
                dz = (dz @ self.W[i].T) * sigmoid_d(self.a[i] @ self.W[i] + self.b[i])
            self.W[i] -= self.lr * dW
            self.b[i] -= self.lr * db

    def fit(self, X, y):
        for epoch in range(self.epochs):
            out  = self.forward(X)
            loss = -np.mean(y * np.log(out + 1e-8) + (1-y) * np.log(1-out + 1e-8))
            self.losses.append(loss)
            self.backward(X, y)
            if epoch % 200 == 0:
                preds = (out >= 0.5).astype(int).flatten()
                acc   = np.mean(preds == y) * 100
                print(f"   Epoch {epoch:4d} | Loss: {loss:.4f} | Acc: {acc:.1f}%")

    def predict(self, X):
        out = self.forward(X)
        return (out >= 0.5).astype(int).flatten()

    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y) * 100

# ---- Dataset: Moons ----
X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
X = StandardScaler().fit_transform(X)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n[1] Dataset: make_moons (300 samples, 80/20 split)")
print(f"   Train: {len(Xtr)}  Test: {len(Xte)}")

print("\n[2] Training MLP [2 → 8 → 8 → 1]")
mlp = MLP([2, 8, 8, 1], lr=0.1, epochs=1001)
mlp.fit(Xtr, ytr)

train_acc = mlp.accuracy(Xtr, ytr)
test_acc  = mlp.accuracy(Xte, yte)
print(f"\n   Final Train Accuracy: {train_acc:.1f}%")
print(f"   Final Test  Accuracy: {test_acc:.1f}%")

# ---- Plot ----
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Experiment 8: MLP', fontsize=14, fontweight='bold')

# Decision boundary
xx, yy = np.meshgrid(np.linspace(X[:,0].min()-0.5, X[:,0].max()+0.5, 300),
                     np.linspace(X[:,1].min()-0.5, X[:,1].max()+0.5, 300))
grid = np.c_[xx.ravel(), yy.ravel()]
zz   = mlp.forward(grid).reshape(xx.shape)
axes[0].contourf(xx, yy, zz, levels=50, cmap='RdBu', alpha=0.7)
axes[0].scatter(Xtr[:,0], Xtr[:,1], c=ytr, cmap='RdBu', edgecolors='k', s=30)
axes[0].set_title('Decision Boundary (Train)')
axes[0].set_xlabel('x1'); axes[0].set_ylabel('x2')

axes[1].contourf(xx, yy, zz, levels=50, cmap='RdBu', alpha=0.7)
axes[1].scatter(Xte[:,0], Xte[:,1], c=yte, cmap='RdBu', edgecolors='k', s=40)
axes[1].set_title(f'Test Set (Acc={test_acc:.1f}%)')
axes[1].set_xlabel('x1'); axes[1].set_ylabel('x2')

# Loss curve
axes[2].plot(mlp.losses, 'b-', linewidth=1.5)
axes[2].set_title('Training Loss'); axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Binary Cross-Entropy'); axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp8_mlp.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n   Saved: exp8_mlp.png")
print("✔ Experiment 8 Complete.\n")
