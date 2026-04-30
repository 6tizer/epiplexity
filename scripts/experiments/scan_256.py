"""
Epiplexity Scanner: All 256 ECA Rules
======================================

Runs every Elementary Cellular Automaton rule (0-255),
measures epiplexity proxy for each, and produces a ranked plot.

Quick scan mode: fewer training steps, smaller grid — gets results in ~5 minutes.
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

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
        left   = np.roll(grid[t-1], 1)
        right  = np.roll(grid[t-1], -1)
        idx = (left << 2) | (grid[t-1] << 1) | right
        grid[t] = (rule_number >> idx) & 1
    return grid


def prepare_dataset(grid, context_len=64, stride=32):
    bits = grid.flatten().astype(np.int32)
    inputs, targets = [], []
    for i in range(0, len(bits) - context_len - 1, stride):
        inputs.append(bits[i : i + context_len])
        targets.append(bits[i + 1 : i + context_len + 1])
    if not inputs:
        return None, None
    return np.array(inputs), np.array(targets)


# ============================================================
# Tiny Transformer (even smaller for speed)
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
        qkv = self.qkv_proj(x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        scale = self.head_dim ** 0.5
        attn = (q @ k.transpose(0, 1, 3, 2)) / scale
        causal_mask = mx.triu(mx.full((L, L), -1e9), k=1)
        attn = attn + causal_mask
        attn = mx.softmax(attn, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, L, D)
        return self.out_proj(out)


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
    def __init__(self, context_len=64, dim=48, n_layers=2, n_heads=4):
        super().__init__()
        self.context_len = context_len
        self.tok_emb = Embedding(2, dim)
        self.pos_emb = Embedding(context_len, dim)
        self.blocks = [TransformerBlock(dim, n_heads) for _ in range(n_layers)]
        self.ln_f = LayerNorm(dim)
        self.head = Linear(dim, 2)

    def __call__(self, x):
        B, L = x.shape
        tok = self.tok_emb(x)
        pos = self.pos_emb(mx.arange(L))
        h = tok + pos
        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)
        return self.head(h)


# ============================================================
# Training
# ============================================================

def cross_entropy_loss(model, x, y):
    logits = model(x)
    B, L, V = logits.shape
    log_probs = mx.log(mx.softmax(logits.reshape(-1, V), axis=-1))
    targets_flat = y.reshape(-1)
    correct = log_probs[mx.arange(B * L), targets_flat]
    return -correct.mean()


def train_and_measure(rule_num, width=48, steps=512, context_len=64,
                      n_train=200, lr=3e-4, batch_size=32):
    """Train a model on one ECA rule, return epiplexity proxy."""
    grid = run_eca(rule_num, width, steps)
    inputs, targets = prepare_dataset(grid, context_len, stride=32)
    if inputs is None or len(inputs) < batch_size:
        return None, None, None

    model = BitTransformer(context_len=context_len, dim=48, n_layers=2, n_heads=4)
    n_samples = len(inputs)

    losses = []
    for step in range(n_train):
        idx = np.random.randint(0, n_samples, batch_size)
        x_batch = mx.array(inputs[idx])
        y_batch = mx.array(targets[idx])

        loss, grads = nn.value_and_grad(model, cross_entropy_loss)(model, x_batch, y_batch)
        optimizer = optim.AdamW(learning_rate=lr)
        # manual SGD-ish since we recreate each time... actually let's fix this
        mx.eval(model.state)

    # Proper training loop with persistent optimizer
    model = BitTransformer(context_len=context_len, dim=48, n_layers=2, n_heads=4)
    optimizer = optim.AdamW(learning_rate=lr)
    losses = []

    for step in range(n_train):
        idx = np.random.randint(0, n_samples, batch_size)
        x_batch = mx.array(inputs[idx])
        y_batch = mx.array(targets[idx])

        loss, grads = nn.value_and_grad(model, cross_entropy_loss)(model, x_batch, y_batch)
        optimizer.update(model, grads)
        mx.eval(model.state, optimizer.state)
        losses.append(float(loss))

    final = losses[-1]
    area = sum(l - final for l in losses)
    return area, final, losses


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Epiplexity Scanner — All 256 ECA Rules")
    print("=" * 60)
    print()

    results = {}
    t0 = time.time()

    for rule_num in range(256):
        area, final, losses = train_and_measure(rule_num)
        if area is None:
            results[rule_num] = dict(area=0, final=1.0)
            print(f"  Rule {rule_num:3d}  →  skipped (too little data)")
        else:
            results[rule_num] = dict(area=area, final=final)
            bar = "█" * int(min(area, 80))
            print(f"  Rule {rule_num:3d}  epiplexity={area:7.1f}  final_loss={final:.4f}  {bar}")

        if (rule_num + 1) % 32 == 0:
            elapsed = time.time() - t0
            remaining = elapsed / (rule_num + 1) * (256 - rule_num - 1)
            print(f"  ── {rule_num+1}/256 done  ({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)")

    total_time = time.time() - t0
    print(f"\n  Total time: {total_time:.1f}s")

    # ========================================================
    # Sort by epiplexity
    # ========================================================

    ranked = sorted(results.items(), key=lambda x: x[1]['area'], reverse=True)

    print("\n" + "=" * 60)
    print("  TOP 20 HIGHEST EPIPLEXITY RULES")
    print("=" * 60)
    for i, (rn, d) in enumerate(ranked[:20]):
        print(f"  {i+1:2d}. Rule {rn:3d}  epiplexity={d['area']:7.1f}  final_loss={d['final']:.4f}")

    print("\n  BOTTOM 5 (lowest epiplexity):")
    for rn, d in ranked[-5:]:
        print(f"      Rule {rn:3d}  epiplexity={d['area']:7.1f}  final_loss={d['final']:.4f}")

    # ========================================================
    # Visualization
    # ========================================================

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # (a) Bar chart: all 256 rules, sorted by epiplexity
    ax = axes[0, 0]
    areas = [results[r]['area'] for r in range(256)]
    sorted_areas = sorted(areas, reverse=True)
    colors = plt.cm.viridis(np.linspace(0.1, 0.95, 256))
    ax.bar(range(256), sorted_areas, color=colors, width=1.0)
    ax.set_xlabel('Rank')
    ax.set_ylabel('Epiplexity Proxy')
    ax.set_title('(a) All 256 ECA Rules Ranked by Epiplexity')
    ax.grid(True, alpha=0.3, axis='y')

    # Annotate top 5
    top5_rules = [rn for rn, _ in ranked[:5]]
    for i, rn in enumerate(top5_rules):
        ax.annotate(f'R{rn}', xy=(i, results[rn]['area']),
                    fontsize=7, ha='center', va='bottom', fontweight='bold')

    # (b) 16x16 heatmap: rule number → epiplexity
    ax = axes[0, 1]
    grid_data = np.array(areas).reshape(16, 16)
    im = ax.imshow(grid_data, cmap='inferno', aspect='auto')
    ax.set_xlabel('Rule (low nibble)')
    ax.set_ylabel('Rule (high nibble)')
    ax.set_title('(b) Epiplexity Map (16×16)')
    plt.colorbar(im, ax=ax, label='Epiplexity')

    # Mark top 5
    for rn in top5_rules:
        row, col = rn // 16, rn % 16
        ax.plot(col, row, 'w+', markersize=8, markeredgewidth=2)

    # (c) Top 6 rules: show their ECA patterns
    top6_rules = [rn for rn, _ in ranked[:6]]
    combined = []
    labels = []
    for rn in top6_rules:
        g = run_eca(rn, 80, 80)
        combined.append(g)
        labels.append(f"Rule {rn}\nepip={results[rn]['area']:.0f}")

    combined_strip = np.hstack(combined)
    ax = axes[1, 0]
    ax.imshow(combined_strip, cmap='binary', aspect='auto')
    # Draw separators
    for i in range(1, 6):
        ax.axvline(x=i * 80 - 0.5, color='red', linewidth=1, alpha=0.7)
    ax.set_xticks([40 + i * 80 for i in range(6)])
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_yticks([])
    ax.set_title('(c) Top 6 Rules — ECA Patterns')

    # (d) Scatter: epiplexity vs final loss
    ax = axes[1, 1]
    all_areas = [results[r]['area'] for r in range(256)]
    all_finals = [results[r]['final'] for r in range(256)]
    scatter = ax.scatter(all_finals, all_areas, c=all_areas, cmap='viridis',
                        s=20, alpha=0.7, edgecolors='gray', linewidth=0.3)
    ax.set_xlabel('Final Loss')
    ax.set_ylabel('Epiplexity Proxy')
    ax.set_title('(d) Epiplexity vs Final Loss')
    ax.grid(True, alpha=0.3)

    # Annotate top 5
    for rn in top5_rules:
        ax.annotate(f'R{rn}', xy=(results[rn]['final'], results[rn]['area']),
                    fontsize=7, fontweight='bold')

    plt.suptitle(
        'Epiplexity Scanner: All 256 Elementary Cellular Automaton Rules',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "epiplexity-256-rules.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved → {out_path}")


if __name__ == "__main__":
    main()
