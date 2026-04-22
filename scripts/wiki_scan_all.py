"""
Scan ALL Wiki Articles — Epiplexity Leaderboard
=================================================
"""

import os, re, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import mlx.core as mx
from mlx_lm import load


def load_wiki_article(path):
    with open(path, 'r') as f:
        content = f.read()
    parts = content.split('---', 2)
    body = parts[2].strip() if len(parts) >= 3 else content
    body = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', body)
    # Extract title from frontmatter
    title_match = re.search(r'title:\s*(.+)', content)
    title = title_match.group(1).strip() if title_match else os.path.basename(path).replace('.md', '')
    # Extract tags
    tags_match = re.search(r'tags:\s*\[(.*?)\]', content)
    tags = [t.strip() for t in tags_match.group(1).split(',')] if tags_match else []
    return title, tags, body


def compute_perplexity(model, tokenizer, text, max_length=256):
    tokens = tokenizer.encode(text)
    if len(tokens) > max_length:
        tokens = tokens[:max_length]
    if len(tokens) < 10:
        return None
    
    input_ids = mx.array([tokens])
    logits = model(input_ids)
    
    log_probs = []
    for i in range(len(tokens) - 1):
        token_logit = logits[0, i]
        max_logit = mx.max(token_logit)
        log_sum_exp = mx.log(mx.sum(mx.exp(token_logit - max_logit))) + max_logit
        log_prob = token_logit[tokens[i + 1]] - log_sum_exp
        log_probs.append(float(log_prob))
    
    avg_neg = -np.mean(log_probs)
    return np.exp(avg_neg)


def main():
    print("=" * 60)
    print("  Wiki Epiplexity Scanner — ALL Articles")
    print("=" * 60)

    # Load models
    print("\n  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("    1B ready")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("    3B ready")

    # Scan all articles
    wiki_dir = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"
    files = sorted([f for f in os.listdir(wiki_dir) if f.endswith('.md')])
    print(f"\n  Found {len(files)} articles\n")

    results = []
    t0 = time.time()

    for i, fname in enumerate(files):
        path = os.path.join(wiki_dir, fname)
        title, tags, body = load_wiki_article(path)
        
        if len(body) < 50:
            continue
        
        ppl1 = compute_perplexity(m1, t1, body)
        ppl3 = compute_perplexity(m3, t3, body)
        
        if ppl1 is None or ppl3 is None:
            continue
        
        gap = ppl1 / max(ppl3, 0.1)
        results.append({
            'title': title,
            'tags': tags,
            'length': len(body),
            'ppl1': ppl1,
            'ppl3': ppl3,
            'gap': gap,
            'avg_ppl': (ppl1 + ppl3) / 2,
        })
        
        if (i + 1) % 40 == 0 or i == len(files) - 1:
            elapsed = time.time() - t0
            remaining = elapsed / (i + 1) * (len(files) - i - 1)
            print(f"  {i+1}/{len(files)} done  ({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)")

    total_time = time.time() - t0
    print(f"\n  Total: {len(results)} articles scanned in {total_time:.0f}s")

    # Sort by avg perplexity (highest = most "surprising" content)
    by_ppl = sorted(results, key=lambda x: x['avg_ppl'], reverse=True)
    by_gap = sorted(results, key=lambda x: x['gap'], reverse=True)

    # ========================================================
    # Print rankings
    # ========================================================

    print("\n" + "=" * 60)
    print("  TOP 15 HIGHEST PERPLEXITY (most information-dense)")
    print("=" * 60)
    for i, r in enumerate(by_ppl[:15]):
        tags_str = ', '.join(r['tags'][:2]) if r['tags'] else '-'
        print(f"  {i+1:2d}. {r['title'][:30]:30s}  1B={r['ppl1']:6.1f}  3B={r['ppl3']:6.1f}  gap={r['gap']:.2f}x  [{tags_str}]")

    print("\n  BOTTOM 5 (most predictable / least info-dense):")
    for r in by_ppl[-5:]:
        tags_str = ', '.join(r['tags'][:2]) if r['tags'] else '-'
        print(f"      {r['title'][:30]:30s}  1B={r['ppl1']:6.1f}  3B={r['ppl3']:6.1f}  gap={r['gap']:.2f}x  [{tags_str}]")

    print("\n  TOP 10 HIGHEST EPIPLEXITY GAP (1B vs 3B):")
    for i, r in enumerate(by_gap[:10]):
        print(f"  {i+1:2d}. {r['title'][:30]:30s}  gap={r['gap']:.2f}x  (1B={r['ppl1']:.1f} → 3B={r['ppl3']:.1f})")

    # ========================================================
    # Visualization
    # ========================================================

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # (a) Distribution of perplexity
    ax = axes[0, 0]
    avg_ppls = [r['avg_ppl'] for r in results]
    ppl1s = [r['ppl1'] for r in results]
    ppl3s = [r['ppl3'] for r in results]
    ax.hist(ppl1s, bins=30, alpha=0.6, color='#e74c3c', label='Llama 1B')
    ax.hist(ppl3s, bins=30, alpha=0.6, color='#3498db', label='Llama 3B')
    ax.set_xlabel('Perplexity')
    ax.set_ylabel('Number of Articles')
    ax.set_title('(a) Perplexity Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (b) Scatter: 1B vs 3B
    ax = axes[0, 1]
    gaps = [r['gap'] for r in results]
    sc = ax.scatter(ppl3s, ppl1s, c=gaps, cmap='RdYlGn_r', s=25, alpha=0.7, edgecolors='gray', linewidth=0.3)
    lim = max(max(ppl1s), max(ppl3s)) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', alpha=0.3, label='Equal')
    ax.set_xlabel('Llama 3B Perplexity')
    ax.set_ylabel('Llama 1B Perplexity')
    ax.set_title('(b) 1B vs 3B (color = gap ratio)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax, label='Gap (1B/3B)')

    # Annotate top 5 outliers
    for r in by_ppl[:5]:
        ax.annotate(r['title'][:10], xy=(r['ppl3'], r['ppl1']), fontsize=6, alpha=0.8)

    # (c) Top 15 ranked bar chart
    ax = axes[1, 0]
    top15 = by_ppl[:15]
    names = [r['title'][:12] for r in top15]
    vals1 = [r['ppl1'] for r in top15]
    vals3 = [r['ppl3'] for r in top15]
    x = np.arange(len(top15))
    ax.barh(x - 0.15, vals1, 0.3, color='#e74c3c', alpha=0.8, label='1B')
    ax.barh(x + 0.15, vals3, 0.3, color='#3498db', alpha=0.8, label='3B')
    ax.set_yticks(x)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel('Perplexity')
    ax.set_title('(c) Top 15 Most Information-Dense')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()

    # (d) Gap distribution
    ax = axes[1, 1]
    ax.hist(gaps, bins=25, color='#2ecc71', alpha=0.7, edgecolor='gray')
    ax.axvline(x=np.mean(gaps), color='red', linestyle='--', label=f'Mean={np.mean(gaps):.2f}x')
    ax.set_xlabel('Epiplexity Gap (1B / 3B)')
    ax.set_ylabel('Number of Articles')
    ax.set_title('(d) Distribution of Epiplexity Gap')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        f'Wiki Epiplexity Scanner — {len(results)} Articles\n'
        'Which knowledge articles have the most learnable structure?',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "epiplexity-wiki-all.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved → {out_path}")

    # Save full ranking as text
    ranking_path = os.path.join(out_dir, "wiki-epiplexity-ranking.txt")
    with open(ranking_path, 'w') as f:
        f.write("Wiki Epiplexity Ranking — Sorted by Average Perplexity\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"{'Rank':>4s}  {'Title':35s}  {'1B':>7s}  {'3B':>7s}  {'Gap':>6s}  {'Chars':>5s}\n")
        f.write("-" * 80 + "\n")
        for i, r in enumerate(by_ppl):
            f.write(f"{i+1:4d}  {r['title'][:35]:35s}  {r['ppl1']:7.1f}  {r['ppl3']:7.1f}  {r['gap']:5.2f}x  {r['length']:5d}\n")
    print(f"✅ Full ranking saved → {ranking_path}")


if __name__ == "__main__":
    main()
