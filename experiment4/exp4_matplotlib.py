# ============================================================
# EXPERIMENT 4: Matplotlib
# ============================================================
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 55)
print("        EXPERIMENT 4: Matplotlib")
print("=" * 55)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle('Experiment 4: Matplotlib Visualizations', fontsize=16, fontweight='bold')

# --- Plot 1: Line Plot ---
ax = axes[0, 0]
x = np.linspace(0, 2 * np.pi, 200)
ax.plot(x, np.sin(x), label='sin(x)', color='blue', linewidth=2)
ax.plot(x, np.cos(x), label='cos(x)', color='red',  linewidth=2, linestyle='--')
ax.set_title('Line Plot: sin & cos')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.grid(True, alpha=0.3)

# --- Plot 2: Bar Chart ---
ax = axes[0, 1]
categories = ['A', 'B', 'C', 'D', 'E']
values     = [23, 45, 12, 67, 34]
colors     = ['#4C72B0','#55A868','#C44E52','#8172B2','#CCB974']
ax.bar(categories, values, color=colors, edgecolor='black')
ax.set_title('Bar Chart')
ax.set_xlabel('Category')
ax.set_ylabel('Value')
for i, v in enumerate(values):
    ax.text(i, v + 0.5, str(v), ha='center', fontweight='bold')

# --- Plot 3: Scatter Plot ---
ax = axes[0, 2]
np.random.seed(42)
x_s = np.random.randn(100)
y_s = 2 * x_s + np.random.randn(100) * 0.5
ax.scatter(x_s, y_s, alpha=0.6, color='purple', edgecolors='black', s=40)
m, b = np.polyfit(x_s, y_s, 1)
ax.plot(np.sort(x_s), m * np.sort(x_s) + b, 'r-', linewidth=2, label='Best Fit')
ax.set_title('Scatter Plot')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.legend()

# --- Plot 4: Histogram ---
ax = axes[1, 0]
data = np.random.normal(60, 15, 500)
n, bins, patches = ax.hist(data, bins=25, color='steelblue', edgecolor='black', alpha=0.7)
ax.set_title('Histogram (Normal Distribution)')
ax.set_xlabel('Value')
ax.set_ylabel('Frequency')
ax.axvline(np.mean(data), color='red', linestyle='--', label=f'Mean={np.mean(data):.1f}')
ax.legend()

# --- Plot 5: Pie Chart ---
ax = axes[1, 1]
labels  = ['NumPy', 'Pandas', 'Matplotlib', 'Scikit-learn', 'SciPy']
sizes   = [30, 25, 20, 15, 10]
explode = (0.05, 0.05, 0.05, 0.05, 0.05)
ax.pie(sizes, labels=labels, explode=explode, autopct='%1.1f%%',
       shadow=True, startangle=90)
ax.set_title('Pie Chart')

# --- Plot 6: Heatmap ---
ax = axes[1, 2]
matrix = np.random.rand(6, 6)
im = ax.imshow(matrix, cmap='hot', aspect='auto')
plt.colorbar(im, ax=ax)
ax.set_title('Heatmap')
ax.set_xlabel('Column')
ax.set_ylabel('Row')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp4_matplotlib.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n   Saved: exp4_matplotlib.png")
print("✔ Experiment 4 Complete.\n")
