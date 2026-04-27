# ============================================================
# EXPERIMENT 9: Optimizers (Gradient Descent, SGD, Adam)
# ============================================================
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 55)
print("        EXPERIMENT 9: Optimizers")
print("=" * 55)

# ---- Simple 1D loss: f(w) = w^2 (minimum at 0) ----
def loss(w):     return w**2
def grad_loss(w): return 2 * w

# ---- Optimizers ----
def batch_gradient_descent(w_init=5.0, lr=0.1, iters=50):
    w, history = w_init, [w_init]
    for _ in range(iters):
        g = grad_loss(w)
        w = w - lr * g
        history.append(w)
    return history

def sgd_momentum(w_init=5.0, lr=0.1, momentum=0.9, iters=50):
    w, v, history = w_init, 0, [w_init]
    for _ in range(iters):
        g = grad_loss(w) + np.random.randn() * 0.5  # simulate noisy gradient
        v = momentum * v - lr * g
        w = w + v
        history.append(w)
    return history

def adam(w_init=5.0, lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8, iters=50):
    w, m, v, history = w_init, 0, 0, [w_init]
    for t in range(1, iters+1):
        g  = grad_loss(w)
        m  = beta1 * m + (1 - beta1) * g
        v  = beta2 * v + (1 - beta2) * g**2
        m_ = m / (1 - beta1**t)
        v_ = v / (1 - beta2**t)
        w  = w - lr * m_ / (np.sqrt(v_) + eps)
        history.append(w)
    return history

gd_hist   = batch_gradient_descent()
sgd_hist  = sgd_momentum()
adam_hist = adam()

np.random.seed(42)
print("\n[1] Gradient Descent (lr=0.1)")
print("   Iter | w value  | Loss")
print("   -----|----------|------")
for i in [0, 10, 20, 30, 40, 50]:
    w = gd_hist[i]
    print(f"   {i:3d}  | {w:+.6f} | {loss(w):.6f}")

print("\n[2] SGD + Momentum (lr=0.1, mom=0.9)")
np.random.seed(42)
sgd_hist = sgd_momentum()
print("   Iter | w value  | Loss")
print("   -----|----------|------")
for i in [0, 10, 20, 30, 40, 50]:
    w = sgd_hist[i]
    print(f"   {i:3d}  | {w:+.6f} | {loss(w):.6f}")

print("\n[3] Adam (lr=0.1)")
for i in [0, 10, 20, 30, 40, 50]:
    w = adam_hist[i]
    print(f"   {i:3d}  | {w:+.6f} | {loss(w):.6f}")

# ---- Neural Network comparison ----
print("\n[4] Optimizers on MLP (XOR Problem)")
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
X = StandardScaler().fit_transform(X)
y = y.reshape(-1, 1)

def sigmoid(z):    return 1 / (1 + np.exp(-z))
def init_params(sizes):
    np.random.seed(42)
    W = [np.random.randn(sizes[i], sizes[i+1]) * 0.3 for i in range(len(sizes)-1)]
    b = [np.zeros((1, sizes[i+1])) for i in range(len(sizes)-1)]
    return W, b

def forward_pass(X, W, b):
    a = X
    for i, (w, bi) in enumerate(zip(W, b)):
        z = a @ w + bi
        a = sigmoid(z)
    return a

def compute_gradients(X, y, W, b):
    m = len(X)
    a_list = [X]
    for w, bi in zip(W, b):
        a_list.append(sigmoid(a_list[-1] @ w + bi))
    out = a_list[-1]
    loss = -np.mean(y*np.log(out+1e-8) + (1-y)*np.log(1-out+1e-8))
    dz = out - y
    gW, gb = [], []
    for i in range(len(W)-1, -1, -1):
        gW.insert(0, a_list[i].T @ dz / m)
        gb.insert(0, np.sum(dz, axis=0, keepdims=True) / m)
        if i > 0:
            dz = (dz @ W[i].T) * (a_list[i] * (1 - a_list[i]))
    return gW, gb, loss

def train_gd(X, y, epochs=500, lr=0.3):
    W, b = init_params([2,8,1]); losses = []
    for _ in range(epochs):
        gW, gb, lv = compute_gradients(X, y, W, b)
        for i in range(len(W)):
            W[i] -= lr * gW[i]; b[i] -= lr * gb[i]
        losses.append(lv)
    return losses

def train_adam(X, y, epochs=500, lr=0.01):
    W, b = init_params([2,8,1])
    mW = [np.zeros_like(w) for w in W]; vW = [np.zeros_like(w) for w in W]
    mb = [np.zeros_like(bi) for bi in b]; vb = [np.zeros_like(bi) for bi in b]
    beta1, beta2, eps = 0.9, 0.999, 1e-8; losses = []
    for t in range(1, epochs+1):
        gW, gb, lv = compute_gradients(X, y, W, b)
        for i in range(len(W)):
            mW[i] = beta1*mW[i] + (1-beta1)*gW[i]
            vW[i] = beta2*vW[i] + (1-beta2)*gW[i]**2
            mW_c  = mW[i] / (1 - beta1**t)
            vW_c  = vW[i] / (1 - beta2**t)
            W[i] -= lr * mW_c / (np.sqrt(vW_c) + eps)
            mb[i] = beta1*mb[i] + (1-beta1)*gb[i]
            vb[i] = beta2*vb[i] + (1-beta2)*gb[i]**2
            mb_c  = mb[i] / (1 - beta1**t)
            vb_c  = vb[i] / (1 - beta2**t)
            b[i] -= lr * mb_c / (np.sqrt(vb_c) + eps)
        losses.append(lv)
    return losses

gd_losses   = train_gd(X, y)
adam_losses = train_adam(X, y)
print(f"   GD  final loss:   {gd_losses[-1]:.4f}")
print(f"   Adam final loss:  {adam_losses[-1]:.4f}")

# ---- Plot ----
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Experiment 9: Optimizers', fontsize=14, fontweight='bold')

# 1D convergence
w_range = np.linspace(-6, 6, 200)
axes[0].plot(w_range, loss(w_range), 'k-', linewidth=2, label='f(w)=w²')
np.random.seed(42)
gd2   = batch_gradient_descent(iters=20)
np.random.seed(42)
sgd2  = sgd_momentum(iters=20)
adam2 = adam(iters=20)
axes[0].plot(gd2,   [loss(w) for w in gd2],   'b-o', markersize=4, label='GD')
axes[0].plot(sgd2,  [loss(w) for w in sgd2],  'r-s', markersize=4, label='SGD+Momentum')
axes[0].plot(adam2, [loss(w) for w in adam2], 'g-^', markersize=4, label='Adam')
axes[0].set_title('1D Optimization Path'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[0].set_xlabel('w'); axes[0].set_ylabel('f(w)')

# Loss curves
axes[1].plot(gd_losses,   'b-', linewidth=2, label='Gradient Descent')
axes[1].plot(adam_losses, 'g-', linewidth=2, label='Adam')
axes[1].set_title('MLP Training Loss'); axes[1].legend()
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss'); axes[1].grid(True, alpha=0.3)

# Optimizer summary table
ax = axes[2]; ax.axis('off')
table_data = [
    ['Optimizer',    'Update Rule',                         'Adapts LR'],
    ['Gradient Descent', 'w -= lr * g',                    'No'],
    ['SGD+Momentum', 'v = β·v - lr·g; w += v',             'No'],
    ['RMSProp',      'w -= lr·g/√(v+ε)',                   'Yes'],
    ['Adam',         'w -= lr·m̂/√(v̂+ε)',                  'Yes'],
    ['AdaGrad',      'w -= lr·g/√(Σg²+ε)',                 'Yes'],
]
tbl = ax.table(cellText=table_data[1:], colLabels=table_data[0],
               loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 2)
ax.set_title('Optimizer Summary', fontweight='bold', pad=60)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp9_optimizer.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n   Saved: exp9_optimizer.png")
print("✔ Experiment 9 Complete.\n")
