# ============================================================
# EXPERIMENT 10: RNN & CNN (from scratch)
# ============================================================
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 55)
print("        EXPERIMENT 10: RNN & CNN")
print("=" * 55)

# ===========================================================
# PART A: RNN — Sequence Prediction (sine wave)
# ===========================================================
print("\n─── PART A: RNN (Recurrent Neural Network) ───")

def sigmoid(z):   return 1 / (1 + np.exp(-z))
def tanh(z):      return np.tanh(z)
def tanh_d(z):    return 1 - np.tanh(z)**2

class SimpleRNN:
    """
    Vanilla RNN: h_t = tanh(Wxh·x_t + Whh·h_{t-1} + bh)
                 y_t = Sigmoid(Why·h_t + by)
    """
    def __init__(self, input_size=1, hidden_size=16, output_size=1, lr=0.001):
        self.hidden = hidden_size
        self.lr = lr
        np.random.seed(42)
        scale = 0.1
        self.Wxh = np.random.randn(input_size,   hidden_size) * scale
        self.Whh = np.random.randn(hidden_size,  hidden_size) * scale
        self.bh  = np.zeros((1, hidden_size))
        self.Why = np.random.randn(hidden_size,  output_size) * scale
        self.by  = np.zeros((1, output_size))

    def forward(self, X_seq):
        # X_seq: (T, input_size)
        T = len(X_seq)
        self.hs = [np.zeros((1, self.hidden))]
        self.xs = X_seq
        self.ys = []
        for t in range(T):
            xt = X_seq[t].reshape(1, -1)
            ht = tanh(xt @ self.Wxh + self.hs[-1] @ self.Whh + self.bh)
            yt = ht @ self.Why + self.by
            self.hs.append(ht)
            self.ys.append(yt)
        return np.array(self.ys).squeeze()

    def backward(self, X_seq, y_target):
        T   = len(X_seq)
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh  = np.zeros_like(self.bh)
        dWhy = np.zeros_like(self.Why)
        dby  = np.zeros_like(self.by)
        dh_next = np.zeros((1, self.hidden))
        # Only compute output gradient at the last time step
        y_scalar  = np.array(y_target).ravel()[0]
        dy_last   = self.ys[-1] - y_scalar
        dWhy = self.hs[-1].T * dy_last
        dby  = np.full_like(self.by, float(np.array(dy_last).ravel()[0]))
        dh_next = dy_last * self.Why.T
        for t in reversed(range(T)):
            dh_raw = dh_next * tanh_d(self.xs[t].reshape(1,-1) @ self.Wxh
                                      + self.hs[t] @ self.Whh + self.bh)
            dWxh += self.xs[t].reshape(-1,1) * dh_raw
            dWhh += self.hs[t].T @ dh_raw
            dbh  += dh_raw
            dh_next = dh_raw @ self.Whh.T
        # Gradient clipping
        for g in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(g, -1, 1, out=g)
        self.Wxh -= self.lr * dWxh
        self.Whh -= self.lr * dWhh
        self.bh  -= self.lr * dbh
        self.Why -= self.lr * dWhy
        self.by  -= self.lr * dby

# Generate sine wave
t_data = np.linspace(0, 4*np.pi, 200)
signal = np.sin(t_data)
seq_len = 20
X_rnn, y_rnn = [], []
for i in range(len(signal) - seq_len):
    X_rnn.append(signal[i:i+seq_len])
    y_rnn.append(signal[i+seq_len])
X_rnn = np.array(X_rnn); y_rnn = np.array(y_rnn)

rnn = SimpleRNN(hidden_size=16, lr=0.005)
rnn_losses = []
print("\n   Training RNN on sine wave prediction...")
for epoch in range(200):
    total_loss = 0
    for i in range(len(X_rnn)):
        pred = rnn.forward(X_rnn[i].reshape(-1, 1))
        total_loss += (pred[-1] - y_rnn[i])**2
        rnn.backward(X_rnn[i].reshape(-1, 1), y_rnn[i:i+1])
    avg_loss = total_loss / len(X_rnn)
    rnn_losses.append(avg_loss)
    if epoch % 50 == 0:
        print(f"   Epoch {epoch:3d} | MSE Loss: {avg_loss:.4f}")

# Predictions
rnn_preds = []
for i in range(len(X_rnn)):
    pred = rnn.forward(X_rnn[i].reshape(-1,1))
    rnn_preds.append(pred[-1])
rnn_preds = np.array(rnn_preds)

# ===========================================================
# PART B: CNN — 1D Convolution
# ===========================================================
print("\n─── PART B: CNN (Convolutional Neural Network) ───")
print("\n[1] 1D Convolution Demo")

def conv1d(signal, kernel, stride=1):
    k = len(kernel)
    out_len = (len(signal) - k) // stride + 1
    return np.array([np.sum(signal[i*stride:i*stride+k] * kernel)
                     for i in range(out_len)])

def relu(z): return np.maximum(0, z)
def max_pool1d(x, pool_size=2):
    return np.array([np.max(x[i:i+pool_size]) for i in range(0, len(x)-pool_size+1, pool_size)])

# Signal
sig = np.array([1,0,1,0,1,1,0,0,1,1,1,0,0,1,0], dtype=float)
edge_kernel    = np.array([-1, 0, 1], dtype=float)
smooth_kernel  = np.array([1/3, 1/3, 1/3], dtype=float)

conv_edge   = conv1d(sig, edge_kernel)
conv_smooth = conv1d(sig, smooth_kernel)
conv_relu   = relu(conv_edge)
pooled      = max_pool1d(conv_relu)

print(f"   Original signal ({len(sig)}):  {sig.astype(int)}")
print(f"   Edge kernel {edge_kernel}: detect transitions")
print(f"   After edge conv ({len(conv_edge)}): {np.round(conv_edge,1)}")
print(f"   After ReLU  ({len(conv_relu)}): {np.round(conv_relu,1)}")
print(f"   After MaxPool ({len(pooled)}): {np.round(pooled,1)}")

print("\n[2] 2D Convolution on 5x5 Image")
image = np.array([
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 5, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0]
], dtype=float)

sharpen = np.array([[0,-1, 0],
                    [-1, 5,-1],
                    [0,-1, 0]], dtype=float)

edge_2d = np.array([[-1,-1,-1],
                    [-1, 8,-1],
                    [-1,-1,-1]], dtype=float)

def conv2d(img, kernel):
    kh, kw = kernel.shape
    oh, ow = img.shape[0]-kh+1, img.shape[1]-kw+1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i,j] = np.sum(img[i:i+kh, j:j+kw] * kernel)
    return out

print("   Original Image:\n", image.astype(int))
print("   After Sharpen filter:\n", conv2d(image, sharpen).astype(int))
print("   After Edge filter:\n",   conv2d(image, edge_2d).astype(int))

# ===========================================================
# PLOTS
# ===========================================================
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
fig.suptitle('Experiment 10: RNN & CNN', fontsize=14, fontweight='bold')

# RNN predictions
axes[0, 0].plot(y_rnn, 'b-',   linewidth=1.5, label='True')
axes[0, 0].plot(rnn_preds, 'r--', linewidth=1.5, label='RNN Predicted')
axes[0, 0].set_title('RNN: Sine Wave Prediction')
axes[0, 0].set_xlabel('Time Step'); axes[0, 0].set_ylabel('Value')
axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

# RNN loss
axes[0, 1].plot(rnn_losses, 'purple', linewidth=2)
axes[0, 1].set_title('RNN Training Loss (MSE)')
axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('MSE')
axes[0, 1].grid(True, alpha=0.3)

# RNN architecture text
ax = axes[0, 2]; ax.axis('off')
txt = ("RNN Architecture\n\n"
       "Input  → [x₁, x₂, ..., x_T]\n\n"
       "Hidden: h_t = tanh(Wxh·x_t\n"
       "             + Whh·h_{t-1} + bh)\n\n"
       "Output: y_t = Why·h_t + by\n\n"
       "Parameters:\n"
       "  Wxh: (1 × 16)\n"
       "  Whh: (16 × 16)\n"
       "  Why: (16 × 1)\n\n"
       "Seq len: 20 | Hidden: 16")
ax.text(0.1, 0.9, txt, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
ax.set_title('RNN Architecture', fontweight='bold')

# 1D conv visualization
axes[1, 0].step(range(len(sig)), sig, 'b-', where='mid', linewidth=2, label='Signal')
axes[1, 0].step(range(len(conv_edge)), conv_edge, 'r-', where='mid', linewidth=2, label='Edge Conv')
axes[1, 0].step(range(len(conv_relu)), conv_relu, 'g-', where='mid', linewidth=2, label='ReLU')
axes[1, 0].set_title('1D Convolution (Edge Detection)')
axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

# 2D image original and filtered
axes[1, 1].imshow(image, cmap='gray', interpolation='nearest')
axes[1, 1].set_title('Original 5×5 Image'); axes[1, 1].axis('off')

axes[1, 2].imshow(conv2d(image, edge_2d), cmap='gray', interpolation='nearest')
axes[1, 2].set_title('After Edge Filter (2D Conv)'); axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp10_rnn_cnn.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n   Saved: exp10_rnn_cnn.png")
print("✔ Experiment 10 Complete.\n")
