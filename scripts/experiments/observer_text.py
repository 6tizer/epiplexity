"""
Observer Experiment: WikiText with Different Observer Sizes
===========================================================

Same WikiText data, 4 different model sizes.
Does "information depends on observer" hold for real text too?
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from datasets import load_dataset

import mlx.core as mx
import mlx.nn as nn
from mlx.nn import Linear, Embedding, LayerNorm, GELU
from mlx.utils import tree_flatten
import mlx.optimizers as optim


# ============================================================
# Model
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


class ByteTransformer(nn.Module):
    def __init__(self, context_len=256, dim=32, n_layers=1, n_heads=2):
        super().__init__()
        self.context_len = context_len
        self.tok_emb = Embedding(256, dim)
        self.pos_emb = Embedding(context_len, dim)
        self.blocks = [TransformerBlock(dim, n_heads) for _ in range(n_layers)]
        self.ln_f = LayerNorm(dim)
        self.head = Linear(dim, 256)

    def __call__(self, x):
        B, L = x.shape
        h = self.tok_emb(x) + self.pos_emb(mx.arange(L))
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln_f(h))


# ============================================================
# Data
# ============================================================

def load_wikitext_bytes():
    print("  Loading WikiText-2...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n".join(l for l in ds["text"] if len(l.strip()) > 20)
    bytes_arr = np.frombuffer(text.encode('utf-8', errors='replace'), dtype=np.uint8).astype(np.int32)
    print(f"    {len(bytes_arr):,} bytes")
    return bytes_arr


def make_dataset(byte_arr, context_len=256, stride=128, max_samples=2000):
    inputs, targets = [], []
    for i in range(0, len(byte_arr) - context_len - 1, stride):
        inputs.append(byte_arr[i : i + context_len])
        targets.append(byte_arr[i + 1 : i + context_len + 1])
        if len(inputs) >= max_samples:
            break
    return np.array(inputs), np.array(targets)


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
                context_len=256, n_steps=600, lr=3e-4, batch_size=32):
    model = ByteTransformer(context_len=context_len, dim=dim,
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
    print("  Observer Experiment on Real Text (WikiText)")
    print("  Same data, different model sizes")
    print("=" * 60)

    # Load shared dataset
    print("\nLoading data...")
    wiki_bytes = load_wikitext_bytes()
    inputs, targets = make_dataset(wiki_bytes, context_len=256, stride=128)
    print(f"  {len(inputs)} training windows\n")

    # Four "students"
    observers = [
        ("Tiny   (1L, dim=16, 2H)",   dict(dim=16,  n_layers=1, n_heads=2),  "#e74c3c"),
        ("Small  (2L, dim=32, 2H)",   dict(dim=32,  n_layers=2, n_heads=2),  "#e67e22"),
        ("Medium (3L, dim=64, 4H)",   dict(dim=64,  n_layers=3, n_heads=4),  "#3498db"),
        ("Large  (4L, dim=128, 4H)",  dict(dim=128, n_layers=4, n_heads=4),  "#2ecc71"),
    ]

    results = {}

    for name, cfg, color in observers:
        print(f"{'─' * 50}")
        print(f"  {name}")
        print(f"{'─' * 50}")

        # Smaller models may need more steps to converge, but keep same for fairness
        losses, area, final, n_params = train_model(
            inputs, targets,
            dim=cfg['dim'], n_layers=cfg['n_layers'], n_heads=cfg['n_heads'],
            context_len=256, n_steps=600, lr=3e-4, batch_size=32
        )

        results[name] = dict(
            losses=losses, area=area, final=final,
            n_params=n_params, color=color
        )
        print(f"  Params: {n_params:>8,}   Final loss: {final:.4f}   Epiplexity: {area:.1f}\n")

    # ========================================================
    # Visualization
    # ========================================================

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Loss curves
    ax = axes[0, 0]
    for name, r in results.items():
        w = 15
        smoothed = np.convolve(r['losses'], np.ones(w)/w, mode='valid')
        label = f"{name.split('(')[0].strip()} ({r['n_params']:,} params)"
        ax.plot(smoothed, label=label, color=r['color'], lw=1.8)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss (nats/byte)')
    ax.set_title('(a) WikiText Learning Curves by Observer Size')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (b) Epiplexity bar chart
    ax = axes[0, 1]
    names = list(results.keys())
    short = [n.split('(')[0].strip() for n in names]
    areas = [results[n]['area'] for n in names]
    colors = [results[n]['color'] for n in names]

    bars = ax.bar(short, areas, color=colors)
    ax.set_ylabel('Epiplexity Proxy')
    ax.set_title('(b) How much structure each observer must learn')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, n in zip(bars, names):
        r = results[n]
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                f"{r['area']:.1f}", ha='center', fontsize=10, fontweight='bold')

    # (c) Epiplexity vs params
    ax = axes[1, 0]
    params = [results[n]['n_params'] for n in names]
    ax.plot(params, areas, 'o-', color='#2c3e50', markersize=10, linewidth=2)
    for n, p, a in zip(names, params, areas):
        ax.annotate(n.split('(')[0].strip(), xy=(p, a),
                    textcoords="offset points", xytext=(15, 5), fontsize=9)
    ax.set_xlabel('Number of Parameters')
    ax.set_ylabel('Epiplexity Proxy')
    ax.set_title('(c) Observer strength vs epiplexity')
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

    # (d) Comparison: ECA vs WikiText (bring in ECA results)
    # ECA Rule 54 observer results from previous experiment
    eca_areas = [64.1, 38.2, 34.8, 45.1]
    eca_params = [4402, 27650, 154434, 802050]

    ax = axes[1, 1]
    ax.plot(eca_params, eca_areas, 's--', color='#9b59b6', markersize=8,
            linewidth=1.5, label='ECA Rule 54 (synthetic)')
    ax.plot(params, areas, 'o-', color='#2c3e50', markersize=8,
            linewidth=1.5, label='WikiText (real text)')
    ax.set_xlabel('Number of Parameters')
    ax.set_ylabel('Epiplexity Proxy')
    ax.set_title('(d) Synthetic data vs Real text')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

    plt.suptitle(
        'Same WikiText — Different Observers\n'
        'Does "information depends on observer" hold for real text?',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "epiplexity-observer-text.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved → {out_path}")

    # Summary
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    for name, r in results.items():
        print(f"  {name:36s}  params={r['n_params']:>8,}  epip={r['area']:6.1f}  final={r['final']:.4f}")

    print(f"\n  Tiny observer epiplexity: {list(results.values())[0]['area']:.1f}")
    print(f"  Medium observer epiplexity: {list(results.values())[2]['area']:.1f}")
    ratio = list(results.values())[0]['area'] / max(list(results.values())[2]['area'], 0.1)
    print(f"  Ratio: {ratio:.1f}x")
    print("-" * 60)


if __name__ == "__main__":
    main()
