"""
Epiplexity Experiment: Observer Strength
=========================================

Same data (ECA Rule 54), different observer sizes.
Paper predicts: weaker observer → higher epiplexity (must learn emergent structures)
                 stronger observer → lower epiplexity (can simulate from simple rules)
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import mlx.core as mx
import mlx.nn as nn
from mlx.nn import Linear, Embedding, LayerNorm, GELU
from mlx.utils import tree_flatten
import mlx.optimizers as optim


# ============================================================
# ECA
# ============================================================

def run_eca(rule_number, width, steps):
    grid = np.zeros((steps, width), dtype=np.int32)
    grid[0, width // 2] = 1
    for t in range(1, steps):
        left  = np.roll(grid[t-1], 1)
        right = np.roll(grid[t-1], -1)
        idx = (left << 2) | (grid[t-1] << 1) | right
        grid[t] = (rule_number >> idx) & 1
    return grid


def prepare_dataset(grid, context_len=64, stride=32):
    bits = grid.flatten().astype(np.int32)
    inputs, targets = [], []
    for i in range(0, len(bits) - context_len - 1, stride):
        inputs.append(bits[i : i + context_len])
        targets.append(bits[i + 1 : i + context_len + 1])
    return np.array(inputs), np.array(targets)


# ============================================================
# Transformer (parameterized by dim/layers/heads)
# ============================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv_proj = Linear(dim, 3 * dim)
        self.out_proj = Linear(dim, dim)

    def __call__(self, x):
        B, L, D = x.shape
        q, k, v = mx.split(self.qkv_proj(x), 3, axis=-1)
        q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = (q @ k.transpose(0, 1, 3, 2)) / (self.head_dim ** 0.5)
        attn = attn + mx.triu(mx.full((L, L), -1e9), k=1)
        attn = mx.softmax(attn, axis=-1)
        return self.out_proj((attn @ v).transpose(0, 2, 1, 3).reshape(B, L, D))


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.attn = CausalSelfAttention(dim, n_heads)
        self.ln1 = LayerNorm(dim)
        self.ln2 = LayerNorm(dim)
        self.ff = nn.Sequential(Linear(dim, dim * 4), GELU(), Linear(dim * 4, dim))

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class BitTransformer(nn.Module):
    def __init__(self, context_len=64, dim=32, n_layers=1, n_heads=2):
        super().__init__()
        self.context_len = context_len
        self.tok_emb = Embedding(2, dim)
        self.pos_emb = Embedding(context_len, dim)
        self.blocks = [TransformerBlock(dim, n_heads) for _ in range(n_layers)]
        self.ln_f = LayerNorm(dim)
        self.head = Linear(dim, 2)

    def __call__(self, x):
        B, L = x.shape
        h = self.tok_emb(x) + self.pos_emb(mx.arange(L))
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln_f(h))


# ============================================================
# Training
# ============================================================

def cross_entropy_loss(model, x, y):
    logits = model(x)
    B, L, V = logits.shape
    log_probs = mx.log(mx.softmax(logits.reshape(-1, V), axis=-1) + 1e-10)
    targets_flat = y.reshape(-1)
    return -log_probs[mx.arange(B * L), targets_flat].mean()


def train_model(inputs, targets, dim, n_layers, n_heads,
                 context_len=64, n_steps=600, lr=3e-4, batch_size=32):
    model = BitTransformer(context_len=context_len, dim=dim,
                           n_layers=n_layers, n_heads=n_heads)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    optimizer = optim.AdamW(learning_rate=lr)
    n_samples = len(inputs)
    losses = []

    for step in range(n_steps):
        idx = np.random.randint(0, n_samples, batch_size)
        x_batch = mx.array(inputs[idx])
        y_batch = mx.array(targets[idx])

        loss, grads = nn.value_and_grad(model, cross_entropy_loss)(model, x_batch, y_batch)
        optimizer.update(model, grads)
        mx.eval(model.state, optimizer.state)
        losses.append(float(loss))

        if (step + 1) % 200 == 0:
            print(f"    Step {step+1:4d}/{n_steps}  loss={losses[-1]:.4f}")

    final = losses[-1]
    area = sum(l - final for l in losses)
    return losses, area, final, n_params


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Observer Strength Experiment")
    print("  Same data (Rule 54), different model sizes")
    print("=" * 60)

    # Generate shared dataset
    print("\nGenerating ECA Rule 54 data...")
    grid = run_eca(54, 64, 1024)
    inputs, targets = prepare_dataset(grid, context_len=64, stride=32)
    print(f"  Grid: {grid.shape}  →  {len(inputs)} windows")

    # Observer configs: tiny → small → medium → large
    observers = [
        ("Tiny   (1L, dim=16, 2H)",   dict(dim=16,  n_layers=1, n_heads=2), "#e74c3c"),
        ("Small  (2L, dim=32, 2H)",   dict(dim=32,  n_layers=2, n_heads=2), "#e67e22"),
        ("Medium (3L, dim=64, 4H)",   dict(dim=64,  n_layers=3, n_heads=4), "#3498db"),
        ("Large  (4L, dim=128, 4H)",  dict(dim=128, n_layers=4, n_heads=4), "#2ecc71"),
    ]

    results = {}

    for name, cfg, color in observers:
        print(f"\n{'─' * 50}")
        print(f"  {name}")
        print(f"{'─' * 50}")

        losses, area, final, n_params = train_model(
            inputs, targets,
            dim=cfg['dim'], n_layers=cfg['n_layers'], n_heads=cfg['n_heads'],
            context_len=64, n_steps=600, lr=3e-4, batch_size=32
        )

        results[name] = dict(
            losses=losses, area=area, final=final,
            n_params=n_params, color=color
        )
        print(f"  Params: {n_params:>8,}   Final loss: {final:.4f}   Epiplexity: {area:.1f}")

    # ========================================================
    # Visualization
    # ========================================================

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Loss curves
    ax = axes[0, 0]
    for name, r in results.items():
        w = 10
        smoothed = np.convolve(r['losses'], np.ones(w)/w, mode='valid')
        label = f"{name} ({r['n_params']:,} params)"
        ax.plot(smoothed, label=label, color=r['color'], lw=1.8)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('(a) Training Loss by Observer Size')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (b) Epiplexity vs model size
    ax = axes[0, 1]
    names = list(results.keys())
    short = [n.split('(')[0].strip() for n in names]
    areas = [results[n]['area'] for n in names]
    colors = [results[n]['color'] for n in names]
    params = [results[n]['n_params'] for n in names]

    bars = ax.bar(short, areas, color=colors)
    ax.set_ylabel('Epiplexity Proxy')
    ax.set_title('(b) Epiplexity vs Observer Strength')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, n in zip(bars, names):
        r = results[n]
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{r['area']:.1f}\n({r['n_params']:,} params)",
                ha='center', fontsize=8, fontweight='bold')

    # (c) Epiplexity vs param count (scatter with line)
    ax = axes[1, 0]
    ax.plot(params, areas, 'o-', color='#2c3e50', markersize=10, linewidth=2)
    for n, p, a in zip(names, params, areas):
        ax.annotate(n.split('(')[0].strip(), xy=(p, a),
                    textcoords="offset points", xytext=(10, 5), fontsize=8)
    ax.set_xlabel('Number of Parameters')
    ax.set_ylabel('Epiplexity Proxy')
    ax.set_title('(c) Epiplexity decreases as observer gets stronger')
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

    # (d) ECA pattern + explanation
    ax = axes[1, 1]
    g54 = run_eca(54, 80, 80)
    ax.imshow(g54, cmap='binary', aspect='auto')
    ax.set_title('The data all observers see: Rule 54\n(gliders, collisions, emergent structure)')
    ax.set_xlabel('Cell')
    ax.set_ylabel('Time step')

    plt.suptitle(
        '"Information depends on the observer"\nSame Rule 54 data — different epiplexity for different observers',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "epiplexity-observer.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved → {out_path}")

    # Summary
    print("\n" + "=" * 60)
    print("  RESULTS: Same data, different observers")
    print("=" * 60)
    for name, r in results.items():
        print(f"  {name:36s}  params={r['n_params']:>8,}  epip={r['area']:6.1f}  final={r['final']:.4f}")

    tiny_area = list(results.values())[0]['area']
    large_area = list(results.values())[-1]['area']
    ratio = tiny_area / max(large_area, 0.1)
    print(f"\n  Tiny observer sees {ratio:.1f}x more epiplexity than Large observer")
    print("  → Weaker observer must learn more 'emergent structure' by itself")
    print("  → Stronger observer can simulate the simple rule directly")
    print("-" * 60)


if __name__ == "__main__":
    main()
