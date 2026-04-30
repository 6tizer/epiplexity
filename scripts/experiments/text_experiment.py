"""
Epiplexity on Real Text: HuggingFace Datasets
==============================================

Compare epiplexity across different text sources:
  1. WikiText-2  — encyclopedia, structured prose
  2. CodeParrot (Python) — code, strong logical structure
  3. Shuffled WikiText — same words, random order (baseline)
  4. Synthetic random chars — pure noise control

Uses byte-level tokenization for simplicity (vocab=256).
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
# Model (same as before, vocab=256 for byte-level)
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
        attn = (q @ k.transpose(0, 1, 3, 2)) / (self.head_dim ** 0.5)
        attn = attn + mx.triu(mx.full((L, L), -1e9), k=1)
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


class ByteTransformer(nn.Module):
    """Byte-level GPT for text."""
    def __init__(self, context_len=256, dim=128, n_layers=3, n_heads=4):
        super().__init__()
        self.context_len = context_len
        self.tok_emb = Embedding(256, dim)  # byte vocab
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
# Data loading
# ============================================================

def text_to_bytes(text):
    """Convert text to byte array."""
    return np.frombuffer(text.encode('utf-8', errors='replace'), dtype=np.uint8).astype(np.int32)


def make_dataset_from_bytes(byte_array, context_len=256, stride=128, max_samples=2000):
    """Create (input, target) pairs for next-byte prediction."""
    inputs, targets = [], []
    for i in range(0, len(byte_array) - context_len - 1, stride):
        inputs.append(byte_array[i : i + context_len])
        targets.append(byte_array[i + 1 : i + context_len + 1])
        if len(inputs) >= max_samples:
            break
    return np.array(inputs), np.array(targets)


def load_wikitext():
    print("  Loading WikiText-2...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n".join(ds["text"])
    # Filter out empty lines
    lines = [l for l in text.split("\n") if len(l.strip()) > 20]
    text = "\n".join(lines)
    print(f"    {len(text):,} chars")
    return text_to_bytes(text)


def load_python_code():
    print("  Loading Python code (CodeParrot)...")
    ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    chunks = []
    total = 0
    for item in ds:
        code = item["content"]
        if len(code) > 100:
            chunks.append(code)
            total += len(code)
        if total > 2_000_000:  # ~2MB of code
            break
    text = "\n".join(chunks)
    print(f"    {len(text):,} chars")
    return text_to_bytes(text)


def make_shuffled(bytes_arr):
    """Shuffle bytes globally — same distribution, no structure."""
    arr = bytes_arr.copy()
    np.random.shuffle(arr)
    return arr


def make_random(n_bytes):
    """Pure random bytes."""
    return np.random.randint(0, 256, n_bytes, dtype=np.int32)


# ============================================================
# Training
# ============================================================

def cross_entropy_loss(model, x, y):
    logits = model(x)
    B, L, V = logits.shape
    log_probs = mx.log(mx.softmax(logits.reshape(-1, V), axis=-1) + 1e-10)
    targets_flat = y.reshape(-1)
    correct = log_probs[mx.arange(B * L), targets_flat]
    return -correct.mean()


def train_model(inputs, targets, context_len=256, dim=128, n_layers=3,
                n_heads=4, n_steps=500, lr=3e-4, batch_size=32):
    model = ByteTransformer(context_len=context_len, dim=dim, n_layers=n_layers, n_heads=n_heads)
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

        if (step + 1) % 100 == 0:
            print(f"    Step {step+1:4d}/{n_steps}  loss={losses[-1]:.4f}")

    final = losses[-1]
    area = sum(l - final for l in losses)
    return losses, area, final, n_params


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Epiplexity on Real Text — HuggingFace Edition")
    print("=" * 60)

    CONTEXT_LEN = 256
    N_STEPS = 500
    MAX_SAMPLES = 2000

    # Load datasets
    print("\n📦 Loading datasets...")
    wikitext_bytes = load_wikitext()
    python_bytes = load_python_code()
    shuffled_bytes = make_shuffled(wikitext_bytes)
    random_bytes = make_random(len(wikitext_bytes))

    datasets = {
        "WikiText (百科全书)": dict(bytes=wikitext_bytes, color="#3498db", emoji="📚"),
        "Python Code (代码)": dict(bytes=python_bytes, color="#2ecc71", emoji="🐍"),
        "Shuffled WikiText": dict(bytes=shuffled_bytes, color="#e67e22", emoji="🔀"),
        "Random Bytes (纯随机)": dict(bytes=random_bytes, color="#e74c3c", emoji="🎲"),
    }

    results = {}

    for name, info in datasets.items():
        print(f"\n{'─' * 50}")
        print(f"  {info['emoji']}  {name}")
        print(f"{'─' * 50}")

        byte_data = info['bytes']
        inputs, targets = make_dataset_from_bytes(
            byte_data, CONTEXT_LEN, stride=128, max_samples=MAX_SAMPLES
        )
        print(f"  {len(byte_data):,} bytes → {len(inputs):,} training windows")

        losses, area, final, n_params = train_model(
            inputs, targets,
            context_len=CONTEXT_LEN, dim=128, n_layers=3, n_heads=4,
            n_steps=N_STEPS, lr=3e-4, batch_size=32
        )

        results[name] = dict(
            losses=losses, area=area, final=final,
            n_params=n_params, color=info['color'], emoji=info['emoji']
        )
        print(f"  Params: {n_params:,}   Final loss: {final:.4f}   Epiplexity: {area:.1f}")

    # ========================================================
    # Visualization
    # ========================================================

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Loss curves
    ax = axes[0, 0]
    for name, r in results.items():
        w = 15
        smoothed = np.convolve(r['losses'], np.ones(w)/w, mode='valid')
        label = f"{r['emoji']} {name}"
        ax.plot(smoothed, label=label, color=r['color'], lw=1.8)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss (nats/byte)')
    ax.set_title('(a) Training Loss Curves')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (b) Epiplexity bar chart
    ax = axes[0, 1]
    names = list(results.keys())
    areas = [results[n]['area'] for n in names]
    colors = [results[n]['color'] for n in names]
    short_names = [n.split('(')[0].strip() for n in names]
    bars = ax.bar(short_names, areas, color=colors)
    ax.set_ylabel('Epiplexity Proxy')
    ax.set_title('(b) Epiplexity by Data Source')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, n in zip(bars, names):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{results[n]['area']:.0f}", ha='center', fontsize=10, fontweight='bold')

    # (c) Final loss comparison
    ax = axes[1, 0]
    finals = [results[n]['final'] for n in names]
    bars = ax.bar(short_names, finals, color=colors, alpha=0.8)
    ax.axhline(y=np.log(256), color='gray', linestyle='--', alpha=0.5, label='Random baseline (ln 256)')
    ax.set_ylabel('Final Loss (nats/byte)')
    ax.set_title('(c) Final Prediction Loss')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    for bar, n in zip(bars, names):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{results[n]['final']:.3f}", ha='center', fontsize=9, fontweight='bold')

    # (d) Text samples
    ax = axes[1, 1]
    ax.axis('off')
    sample_text = ""
    for name, r in results.items():
        sample_text += f"{r['emoji']} {name}\n"
        sample_text += f"   Epiplexity: {r['area']:.1f}\n"
        sample_text += f"   Final loss: {r['final']:.4f}\n\n"

    ax.text(0.05, 0.95, sample_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    ax.set_title('(d) Summary')

    plt.suptitle(
        'Epiplexity on Real Text: Which data source has the most learnable structure?',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "epiplexity-text.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved → {out_path}")

    # Summary
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    ranked = sorted(results.items(), key=lambda x: x[1]['area'], reverse=True)
    for i, (name, r) in enumerate(ranked):
        print(f"  {i+1}. {r['emoji']} {name}")
        print(f"     Epiplexity: {r['area']:.1f}   Final loss: {r['final']:.4f}")

    print("\n" + "-" * 60)
    winner = ranked[0]
    loser = ranked[-1]
    ratio = winner[1]['area'] / max(loser[1]['area'], 0.1)
    print(f"  {winner[1]['emoji']} {winner[0]} 的 epiplexity 是 {loser[0]} 的 {ratio:.1f} 倍")
    print("-" * 60)


if __name__ == "__main__":
    main()
