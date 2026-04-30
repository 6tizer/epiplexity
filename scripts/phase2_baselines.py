"""
Phase 2: Traditional Baselines + Correlation Matrix
====================================================
Compute 4 traditional metrics for all 193 articles:
  1. TTR (Type-Token Ratio)
  2. Compression ratio (gzip)
  3. Average sentence length
  4. Flesch-Kincaid readability
Then correlate with perplexity scores.
"""

import os, re, time, gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

import mlx.core as mx
from mlx_lm import load
import textstat


def load_wiki_article(path):
    with open(path, 'r') as f:
        content = f.read()
    parts = content.split('---', 2)
    body = parts[2].strip() if len(parts) >= 3 else content
    body = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', body)
    title_match = re.search(r'title:\s*(.+)', content)
    title = title_match.group(1).strip() if title_match else os.path.basename(path).replace('.md', '')
    return title, body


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
    return float(np.exp(-np.mean(log_probs)))


def compute_ttr(text):
    """Type-Token Ratio: unique words / total words"""
    words = text.lower().split()
    if not words:
        return 0
    return len(set(words)) / len(words)


def compute_compression_ratio(text):
    """gzip compressed / original size. Lower = more compressible = more repetitive"""
    raw = text.encode('utf-8')
    compressed = gzip.compress(raw)
    return len(compressed) / len(raw)


def compute_avg_sentence_length(text):
    """Average words per sentence"""
    sentences = re.split(r'[.!?。！？\n]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0
    lengths = [len(s.split()) for s in sentences]
    return np.mean(lengths)


def compute_fk_score(text):
    """Flesch-Kincaid readability score (English). Higher = easier to read."""
    try:
        return textstat.flesch_kincaid_grade(text)
    except:
        return 0


def main():
    print("=" * 60)
    print("  Phase 2: Traditional Baselines + Correlation")
    print("=" * 60)

    wiki_dir = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"
    ranking_path = os.path.expanduser(
        "~/Library/Mobile Documents/com~apple~CloudDocs/Hermes/wiki-epiplexity-ranking.txt"
    )

    # Load models
    print("\n  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("    1B ready")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("    3B ready")

    # Load all articles
    files = sorted([f for f in os.listdir(wiki_dir) if f.endswith('.md')])
    print(f"\n  Found {len(files)} articles")

    results = []
    t0 = time.time()

    for i, fname in enumerate(files):
        path = os.path.join(wiki_dir, fname)
        title, body = load_wiki_article(path)

        if len(body) < 50:
            continue

        # Perplexity
        ppl1 = compute_perplexity(m1, t1, body)
        ppl3 = compute_perplexity(m3, t3, body)
        if ppl1 is None or ppl3 is None:
            continue

        # Traditional metrics
        ttr = compute_ttr(body)
        comp_ratio = compute_compression_ratio(body)
        avg_sent_len = compute_avg_sentence_length(body)
        fk_score = compute_fk_score(body)

        results.append({
            'title': title,
            'length': len(body),
            'ppl1': ppl1,
            'ppl3': ppl3,
            'gap': ppl1 / max(ppl3, 0.1),
            'avg_ppl': (ppl1 + ppl3) / 2,
            'ttr': ttr,
            'compression': comp_ratio,
            'avg_sent_len': avg_sent_len,
            'fk_score': fk_score,
        })

        if (i + 1) % 50 == 0 or i == len(files) - 1:
            elapsed = time.time() - t0
            print(f"  {i+1}/{len(files)} done ({elapsed:.0f}s)")

    total_time = time.time() - t0
    print(f"\n  Processed {len(results)} articles in {total_time:.0f}s")

    # ========================================================
    # Correlation analysis
    # ========================================================

    metrics = {
        '1B Perplexity': [r['ppl1'] for r in results],
        '3B Perplexity': [r['ppl3'] for r in results],
        'Epiplexity Gap': [r['gap'] for r in results],
        'TTR': [r['ttr'] for r in results],
        'Compression Ratio': [r['compression'] for r in results],
        'Avg Sentence Length': [r['avg_sent_len'] for r in results],
        'FK Grade Level': [r['fk_score'] for r in results],
    }

    print(f"\n{'=' * 60}")
    print(f"  CORRELATION MATRIX (Spearman ρ)")
    print(f"{'=' * 60}")

    names = list(metrics.keys())
    n = len(names)
    corr_matrix = np.zeros((n, n))
    p_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                corr_matrix[i][j] = 1.0
                p_matrix[i][j] = 0.0
            else:
                rho, pval = stats.spearmanr(metrics[names[i]], metrics[names[j]])
                corr_matrix[i][j] = rho
                p_matrix[i][j] = pval

    # Print key correlations with perplexity
    print(f"\n  Key correlations with 1B Perplexity:")
    for j in range(n):
        if names[j] != '1B Perplexity':
            rho = corr_matrix[0][j]
            sig = '***' if p_matrix[0][j] < 0.001 else '**' if p_matrix[0][j] < 0.01 else '*' if p_matrix[0][j] < 0.05 else ''
            print(f"    vs {names[j]:25s}  ρ={rho:+.3f} {sig}")

    print(f"\n  Key correlations with Epiplexity Gap:")
    for j in range(n):
        if names[j] != 'Epiplexity Gap':
            rho = corr_matrix[2][j]
            sig = '***' if p_matrix[2][j] < 0.001 else '**' if p_matrix[2][j] < 0.01 else '*' if p_matrix[2][j] < 0.05 else ''
            print(f"    vs {names[j]:25s}  ρ={rho:+.3f} {sig}")

    # ========================================================
    # Visualization
    # ========================================================

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # (a) Correlation heatmap
    ax = axes[0]
    short_names = ['1B PPL', '3B PPL', 'Gap', 'TTR', 'Compress', 'SentLen', 'FK Grade']
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(short_names, fontsize=9)
    # Annotate cells
    for i in range(n):
        for j in range(n):
            color = 'white' if abs(corr_matrix[i][j]) > 0.5 else 'black'
            ax.annotate(f'{corr_matrix[i][j]:.2f}', xy=(j, i), ha='center', va='center',
                       fontsize=8, color=color, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Spearman ρ')
    ax.set_title('(a) Correlation Matrix: Perplexity vs Traditional Metrics')

    # (b) Scatter plots — perplexity vs each traditional metric
    ax2 = axes[1]
    x_data = [r['ppl1'] for r in results]
    trad_metrics = {'TTR': [r['ttr'] for r in results],
                    'Compression': [r['compression'] for r in results],
                    'Sentence Length': [r['avg_sent_len'] for r in results],
                    'FK Grade': [r['fk_score'] for r in results]}
    trad_colors = {'TTR': '#e74c3c', 'Compression': '#3498db', 'Sentence Length': '#27ae60', 'FK Grade': '#f39c12'}

    # Normalize all to 0-1 for comparison
    from scipy.stats import zscore
    x_z = zscore(x_data)
    for mi, (mname, mvals) in enumerate(trad_metrics.items()):
        y_z = zscore(mvals)
        rho, _ = stats.spearmanr(x_data, mvals)
        ax2.scatter(x_z, y_z, alpha=0.3, s=15, color=trad_colors[mname], label=f'{mname} (ρ={rho:.2f})')

    ax2.plot([-3, 3], [-3, 3], 'k--', alpha=0.2)
    ax2.set_xlabel('1B Perplexity (z-scored)')
    ax2.set_ylabel('Traditional Metric (z-scored)')
    ax2.set_title('(b) Perplexity vs Traditional Metrics')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(
        f'Phase 2: Traditional Metrics vs Epiplexity ({len(results)} articles)\n'
        'Is perplexity capturing something traditional metrics miss?',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    out_path = os.path.join(out_dir, "phase2-correlation-matrix.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Plot → {out_path}")

    # Save report
    report_path = os.path.join(out_dir, "phase2-correlation-report.txt")
    with open(report_path, 'w') as f:
        f.write("Phase 2: Traditional Baselines vs Epiplexity\n")
        f.write("=" * 70 + "\n\n")

        f.write("Spearman Correlation Matrix\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'':25s}")
        for sn in short_names:
            f.write(f"{sn:>10s}")
        f.write("\n")
        for i, name in enumerate(short_names):
            f.write(f"{name:25s}")
            for j in range(n):
                f.write(f"{corr_matrix[i][j]:10.3f}")
            f.write("\n")

        f.write(f"\n\nSignificance Matrix (p-values)\n")
        f.write("-" * 70 + "\n")
        for i, name in enumerate(short_names):
            f.write(f"{name:25s}")
            for j in range(n):
                f.write(f"{p_matrix[i][j]:10.4f}")
            f.write("\n")

        f.write(f"\n\nKey Findings:\n")
        f.write(f"  - TTR vs 1B PPL:       ρ = {corr_matrix[0][3]:.3f}\n")
        f.write(f"  - Compression vs 1B PPL: ρ = {corr_matrix[0][4]:.3f}\n")
        f.write(f"  - SentLen vs 1B PPL:    ρ = {corr_matrix[0][5]:.3f}\n")
        f.write(f"  - FK Grade vs 1B PPL:   ρ = {corr_matrix[0][6]:.3f}\n")
        f.write(f"  - TTR vs Gap:           ρ = {corr_matrix[2][3]:.3f}\n")
        f.write(f"  - Compression vs Gap:   ρ = {corr_matrix[2][4]:.3f}\n")

    print(f"  ✅ Report → {report_path}")


if __name__ == "__main__":
    main()
