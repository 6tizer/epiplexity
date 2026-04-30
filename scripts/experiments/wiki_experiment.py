"""
Epiplexity on Wiki Knowledge Base
===================================

Measure perplexity of Wiki articles using local LLMs.
"""

import os, re, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import mlx.core as mx
from mlx_lm import load


# ============================================================
# Wiki articles
# ============================================================

WIKI_DIR = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"

# Pre-selected 6 diverse articles
SELECTED = [
    "GPU 租赁",
    "六镜头研究法",
    "并发控制",
    "ContentProvider SQL 注入",
    "MMX-CLI",
    "Wiki Synthesizer",
]


def load_wiki_article(title):
    """Load a wiki article, return clean body text."""
    path = os.path.join(WIKI_DIR, title + ".md")
    with open(path, 'r') as f:
        content = f.read()
    # Strip YAML frontmatter
    parts = content.split('---', 2)
    if len(parts) >= 3:
        body = parts[2].strip()
    else:
        body = content
    # Clean wikilinks
    body = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', body)
    return body


# ============================================================
# Perplexity
# ============================================================

def compute_perplexity(model, tokenizer, text, max_length=512):
    tokens = tokenizer.encode(text)
    if len(tokens) > max_length:
        tokens = tokens[:max_length]
    
    input_ids = mx.array([tokens])
    logits = model(input_ids)
    
    log_probs = []
    for i in range(len(tokens) - 1):
        token_logit = logits[0, i]
        max_logit = mx.max(token_logit)
        log_sum_exp = mx.log(mx.sum(mx.exp(token_logit - max_logit))) + max_logit
        log_prob = token_logit[tokens[i + 1]] - log_sum_exp
        log_probs.append(float(log_prob))
    
    avg_neg_log_prob = -np.mean(log_probs)
    perplexity = np.exp(avg_neg_log_prob)
    return perplexity, log_probs


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Epiplexity on Wiki Knowledge Base")
    print("=" * 60)

    # Load models
    models_config = [
        ("Llama 1B", "mlx-community/Llama-3.2-1B-Instruct-4bit", "#e74c3c"),
        ("Llama 3B", "mlx-community/Llama-3.2-3B-Instruct-4bit", "#3498db"),
    ]
    
    loaded = []
    for name, model_id, color in models_config:
        print(f"  Loading {name}...")
        model, tokenizer = load(model_id)
        loaded.append((name, model, tokenizer, color))
    
    # Load articles
    articles = []
    for title in SELECTED:
        body = load_wiki_article(title)
        articles.append({"title": title, "body": body, "length": len(body)})
        print(f"  {title}: {len(body)} chars")
    
    # Compute perplexity
    results = {}  # {title: {model_name: perplexity}}
    
    for article in articles:
        title = article["title"]
        body = article["body"]
        results[title] = {}
        
        print(f"\n{'─' * 50}")
        print(f"  {title} ({len(body)} chars)")
        print(f"{'─' * 50}")
        
        for name, model, tokenizer, color in loaded:
            t0 = time.time()
            ppl, lp = compute_perplexity(model, tokenizer, body)
            elapsed = time.time() - t0
            results[title][name] = ppl
            print(f"    {name:12s}  perplexity={ppl:8.2f}  ({elapsed:.1f}s)")
    
    # ========================================================
    # Visualization
    # ========================================================
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    titles = list(results.keys())
    short_titles = [t[:8] + "..." if len(t) > 8 else t for t in titles]
    model_names = [name for name, _, _, _ in loaded]
    colors = [c for _, _, _, c in loaded]
    
    # (a) Grouped bar chart
    ax = axes[0]
    x = np.arange(len(titles))
    width = 0.35
    for i, (name, _, _, color) in enumerate(loaded):
        ppls = [results[t][name] for t in titles]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, ppls, width, label=name, color=color, alpha=0.85)
        for bar, val in zip(bars, ppls):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val:.0f}', ha='center', fontsize=7, fontweight='bold')
    
    ax.set_xticks(x)
    ax.set_xticklabels(short_titles, fontsize=8, rotation=25, ha='right')
    ax.set_ylabel('Perplexity')
    ax.set_title('(a) Perplexity by Wiki Article')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # (b) Heatmap
    ax = axes[1]
    data = np.array([[results[t][name] for t in titles] for name, _, _, _ in loaded])
    im = ax.imshow(data, cmap='RdYlGn_r', aspect='auto')
    ax.set_xticks(range(len(titles)))
    ax.set_xticklabels(short_titles, fontsize=8, rotation=25, ha='right')
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=10)
    ax.set_title('(b) Perplexity Heatmap')
    for i in range(len(model_names)):
        for j in range(len(titles)):
            ax.text(j, i, f'{data[i,j]:.0f}', ha='center', va='center',
                    fontsize=10, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Perplexity')
    
    # (c) "Epiplexity gap" ratio
    ax = axes[2]
    weak_name = model_names[0]
    strong_name = model_names[1]
    gaps = [results[t][weak_name] / max(results[t][strong_name], 0.1) for t in titles]
    
    bar_colors = plt.cm.Set2(np.linspace(0, 1, len(titles)))
    bars = ax.bar(short_titles, gaps, color=bar_colors, alpha=0.85)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Equal')
    ax.set_ylabel(f'Perplexity Ratio ({weak_name} / {strong_name})')
    ax.set_title('(c) "Epiplexity Gap"')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticklabels(short_titles, fontsize=8, rotation=25, ha='right')
    for bar, g in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                f'{g:.2f}x', ha='center', fontsize=9, fontweight='bold')
    
    plt.suptitle(
        'Epiplexity on Wiki Knowledge Base\n'
        'Which wiki articles have the most learnable structure?',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    
    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "epiplexity-wiki.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved → {out_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"\n  {'Article':25s} {'Llama 1B':>10s} {'Llama 3B':>10s} {'Gap':>8s}")
    print("  " + "-" * 55)
    
    for t in titles:
        w = results[t][weak_name]
        s = results[t][strong_name]
        ratio = w / max(s, 0.1)
        print(f"  {t[:25]:25s} {w:>10.1f} {s:>10.1f} {ratio:>7.2f}x")
    
    # Rank by epiplexity gap
    ranked = sorted(titles, key=lambda t: results[t][weak_name] / max(results[t][strong_name], 0.1), reverse=True)
    print(f"\n  Highest epiplexity gap: {ranked[0]} ({results[ranked[0]][weak_name] / max(results[ranked[0]][strong_name], 0.1):.2f}x)")
    print(f"  Lowest epiplexity gap:  {ranked[-1]} ({results[ranked[-1]][weak_name] / max(results[ranked[-1]][strong_name], 0.1):.2f}x)")
    print("-" * 60)


if __name__ == "__main__":
    main()
