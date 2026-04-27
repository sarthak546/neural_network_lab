# ============================================================
# EXPERIMENT 5: Perceptron (from scratch)
# ============================================================
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 55)
print("        EXPERIMENT 5: Perceptron")
print("=" * 55)

class Perceptron:
    def __init__(self, learning_rate=0.1, epochs=100):
        self.lr     = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias    = None
        self.errors_ = []

    def step(self, z):
        return 1 if z >= 0 else 0

    def predict(self, X):
        return np.array([self.step(np.dot(x, self.weights) + self.bias) for x in X])

    def fit(self, X, y):
        n_features = X.shape[1]
        self.weights = np.zeros(n_features)
        self.bias    = 0
        for epoch in range(self.epochs):
            errors = 0
            for xi, yi in zip(X, y):
                y_hat = self.step(np.dot(xi, self.weights) + self.bias)
                update = self.lr * (yi - y_hat)
                self.weights += update * xi
                self.bias    += update
                errors += int(update != 0)
            self.errors_.append(errors)
        return self

# ---- AND Gate ----
print("\n[1] AND Gate")
X_and = np.array([[0,0],[0,1],[1,0],[1,1]])
y_and = np.array([0, 0, 0, 1])
p_and = Perceptron(learning_rate=0.1, epochs=20)
p_and.fit(X_and, y_and)
preds = p_and.predict(X_and)
print("   Input  | Target | Predicted")
print("   -------|--------|----------")
for xi, t, p in zip(X_and, y_and, preds):
    print(f"   {xi}  |   {t}    |    {p}")
print(f"   Accuracy: {np.mean(preds == y_and)*100:.0f}%")
print(f"   Weights: {p_and.weights}, Bias: {p_and.bias}")

# ---- OR Gate ----
print("\n[2] OR Gate")
X_or = np.array([[0,0],[0,1],[1,0],[1,1]])
y_or = np.array([0, 1, 1, 1])
p_or = Perceptron(learning_rate=0.1, epochs=20)
p_or.fit(X_or, y_or)
preds_or = p_or.predict(X_or)
print("   Input  | Target | Predicted")
print("   -------|--------|----------")
for xi, t, p in zip(X_or, y_or, preds_or):
    print(f"   {xi}  |   {t}    |    {p}")
print(f"   Accuracy: {np.mean(preds_or == y_or)*100:.0f}%")

# ---- Plot ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Experiment 5: Perceptron', fontsize=14, fontweight='bold')

for ax, (X, y, title, p_model) in zip(axes[:2], [
    (X_and, y_and, 'AND Gate', p_and),
    (X_or,  y_or,  'OR Gate',  p_or)
]):
    for xi, yi in zip(X, y):
        color = 'blue' if yi == 1 else 'red'
        ax.scatter(*xi, color=color, s=200, zorder=3)
        ax.annotate(f"({xi[0]},{xi[1]})", xi, textcoords="offset points",
                    xytext=(5, 5), fontsize=9)
    # Decision boundary
    x_line = np.linspace(-0.2, 1.2, 100)
    if p_model.weights[1] != 0:
        y_line = -(p_model.weights[0] * x_line + p_model.bias) / p_model.weights[1]
        ax.plot(x_line, y_line, 'k-', linewidth=2, label='Decision Boundary')
    ax.set_xlim(-0.3, 1.3); ax.set_ylim(-0.3, 1.3)
    ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xlabel('x1'); ax.set_ylabel('x2')

# Training error curve
axes[2].plot(p_and.errors_, 'b-o', label='AND', linewidth=2)
axes[2].plot(p_or.errors_,  'r-s', label='OR',  linewidth=2)
axes[2].set_title('Training Errors per Epoch')
axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Misclassifications')
axes[2].legend(); axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp5_perceptron.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n   Saved: exp5_perceptron.png")
print("✔ Experiment 5 Complete.\n")
