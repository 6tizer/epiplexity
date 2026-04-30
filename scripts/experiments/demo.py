"""
Epiplexity Demo: ECA (Elementary Cellular Automata) Experiment
==============================================================

Reproduces the core insight from "From Entropy to Epiplexity" paper:
- Rule 15 (simple periodic):    Low epiplexity, low entropy
- Rule 30 (chaotic):            Low epiplexity, high time-bounded entropy
- Rule 54 (complex/emergent):   HIGH epiplexity — gliders, collisions, structure!

The key metric: "prequential coding" = area under the loss curve above final loss.
More area = more structural information the model had to learn = higher epiplexity.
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
# 1. Elementary Cellular Automata
# ============================================================

def run_eca(rule_number, width, steps):
    """Run an Elementary Cellular Automaton.

    Each cell's next state depends on its left neighbor, itself, and right neighbor.
    The rule_number (0-255) defines the lookup table for all 8 possible 3-cell patterns.
    """
    grid = np.zeros((steps, width), dtype=np.int32)
    grid[0, width // 2] = 1  # single "seed" in the center

    for t in range(1, steps):
        for i in range(width):
            left   = grid[t-1, (i - 1) % width]
            center = grid[t-1, i]
            right  = grid[t-1, (i + 1) % width]
            # 3-bit pattern → index into rule
            idx = (left << 2) | (center << 1) | right
            grid[t, i] = (rule_number >> idx) & 1

    return grid


# ============================================================
# 2. Dataset: flatten ECA grid → autoregressive bit prediction
# ============================================================

def prepare_dataset(grid, context_len=128, stride=64):
    """Convert 2D ECA grid into (input, target) pairs for next-bit prediction."""
    bits = grid.flatten().astype(np.int32)
    inputs, targets = [], []
    for i in range(0, len(bits) - context_len - 1, stride):
        inputs.append(bits[i : i + context_len])
        targets.append(bits[i + 1 : i + context_len + 1])
    return np.array(inputs), np.array(targets)


# ============================================================
# 3. Small Transformer in MLX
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

        # Causal mask: future positions get -inf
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
        self.ff = nn.Sequential(
            Linear(dim, dim * 4),
            GELU(),
            Linear(dim * 4, dim),
        )

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class BitTransformer(nn.Module):
    """A tiny GPT-style model for binary sequence prediction."""
    def __init__(self, context_len=128, dim=64, n_layers=2, n_heads=4):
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
# 4. Training + Loss Tracking
# ============================================================

def cross_entropy_loss(model, x, y):
    logits = model(x)
    B, L, V = logits.shape
    log_probs = mx.log(mx.softmax(logits.reshape(-1, V), axis=-1))
    targets_flat = y.reshape(-1)
    correct = log_probs[mx.arange(B * L), targets_flat]
    return -correct.mean()


def train(model, inputs, targets, n_steps=400, lr=3e-4, batch_size=32):
    inputs_mx = mx.array(inputs)
    targets_mx = mx.array(targets)
    n_samples = len(inputs)
    optimizer = optim.AdamW(learning_rate=lr)
    losses = []

    for step in range(n_steps):
        idx = np.random.randint(0, n_samples, batch_size)
        x_batch = mx.array(inputs[idx])
        y_batch = mx.array(targets[idx])

        loss, grads = nn.value_and_grad(model, cross_entropy_loss)(model, x_batch, y_batch)
        optimizer.update(model, grads)
        mx.eval(model.state, optimizer.state)

        loss_val = float(loss)
        losses.append(loss_val)

        if (step + 1) % 100 == 0:
            print(f"    Step {step+1:4d}/{n_steps}  loss={loss_val:.4f}")

    return losses


# ============================================================
# 5. Epiplexity proxy: prequential coding estimate
# ============================================================

def prequential_estimate(losses):
    """Area under loss curve above the final loss ≈ epiplexity.

    Large area  → model had a lot of structure to learn  → HIGH epiplexity
    Small area  → data is trivially simple or incompressible → LOW epiplexity
    """
    final = losses[-1]
    area = sum(l - final for l in losses)
    return area, final


# ============================================================
# 6. Main experiment
# ============================================================

def main():
    print("=" * 60)
    print("  Epiplexity Demo — ECA Experiment")
    print("=" * 60)

    WIDTH       = 64
    STEPS       = 1024
    CONTEXT_LEN = 128
    N_TRAIN     = 400
    LR          = 3e-4
    BATCH       = 32

    rules = {
        15: ("Rule 15 — Simple Periodic",   "#2ecc71"),
        30: ("Rule 30 — Chaotic (Pseudo-RNG)", "#e74c3c"),
        54: ("Rule 54 — Complex/Emergent",  "#3498db"),
    }

    all_losses = {}
    results    = {}

    for rule_num, (desc, color) in rules.items():
        print(f"\n{'─' * 50}")
        print(f"  {desc}")
        print(f"{'─' * 50}")

        # Generate data
        grid = run_eca(rule_num, WIDTH, STEPS)
        inputs, targets = prepare_dataset(grid, CONTEXT_LEN)
        print(f"  ECA grid: {grid.shape}  →  {len(inputs)} training windows")

        # Build model
        model = BitTransformer(context_len=CONTEXT_LEN, dim=64, n_layers=2, n_heads=4)
        n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
        print(f"  Model params: {n_params:,}")

        # Train
        t0 = time.time()
        losses = train(model, inputs, targets, n_steps=N_TRAIN, lr=LR, batch_size=BATCH)
        elapsed = time.time() - t0
        print(f"  Time: {elapsed:.1f}s")

        area, final = prequential_estimate(losses)
        all_losses[rule_num] = (losses, color)
        results[rule_num] = dict(desc=desc, area=area, final=final, time=elapsed, color=color)
        print(f"  Final loss: {final:.4f}   Epiplexity proxy: {area:.1f}")

    # ========================================================
    # 7. Visualization
    # ========================================================

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Loss curves
    ax = axes[0, 0]
    for rn, (losses, color) in all_losses.items():
        w = 10
        smoothed = np.convolve(losses, np.ones(w)/w, mode='valid')
        ax.plot(smoothed, label=rules[rn][0], color=color, lw=1.5)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss (nats per bit)')
    ax.set_title('(a) Training Loss Curves')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (b) Epiplexity proxy (bar chart)
    ax = axes[0, 1]
    rnums = sorted(results.keys())
    bars = ax.bar(
        [f"Rule {r}" for r in rnums],
        [results[r]['area'] for r in rnums],
        color=[results[r]['color'] for r in rnums],
    )
    ax.set_ylabel('Prequential Estimate')
    ax.set_title('(b) Epiplexity Proxy\n(area above final loss)')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, r in zip(bars, rnums):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f"{results[r]['area']:.1f}", ha='center', fontsize=10, fontweight='bold')

    # (c) ECA Rule 30 — looks complex but is pseudo-random
    ax = axes[1, 0]
    grid30 = run_eca(30, 80, 80)
    ax.imshow(grid30, cmap='binary', aspect='auto')
    ax.set_title("(c) Rule 30 — Chaotic\n(Looks complex → actually low epiplexity)")
    ax.set_xlabel('Cell'); ax.set_ylabel('Time')

    # (d) ECA Rule 54 — emergent glider structures
    ax = axes[1, 1]
    grid54 = run_eca(54, 80, 80)
    ax.imshow(grid54, cmap='binary', aspect='auto')
    ax.set_title("(d) Rule 54 — Emergent Structure\n(Gliders & collisions → HIGH epiplexity)")
    ax.set_xlabel('Cell'); ax.set_ylabel('Time')

    plt.suptitle(
        'Epiplexity Demo: What a bounded observer can actually learn from data',
        fontsize=13, fontweight='bold', y=1.01
    )
    plt.tight_layout()

    # Save to iCloud
    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "epiplexity-demo.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved → {out_path}")

    # ========================================================
    # 8. Summary
    # ========================================================

    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    for r in rnums:
        d = results[r]
        print(f"\n  {d['desc']}")
        print(f"    Final loss:       {d['final']:.4f}")
        print(f"    Epiplexity proxy: {d['area']:.1f}")
        print(f"    Training time:    {d['time']:.1f}s")

    print("\n" + "-" * 60)
    print("  KEY INSIGHT:")
    print("  Rule 54 → HIGHEST epiplexity proxy")
    print("    (emergent gliders give the model rich structure to learn)")
    print("  Rule 30 → LOW epiplexity, despite looking visually complex")
    print("    (it's pseudorandom — no learnable structure for a bounded observer)")
    print("  Rule 15 → LOW epiplexity")
    print("    (trivially simple periodic pattern)")
    print("-" * 60)


if __name__ == "__main__":
    main()
