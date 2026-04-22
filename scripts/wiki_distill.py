"""
Knowledge Distillation Pipeline
=================================
Take high-perplexity Wiki articles → let 3B model rewrite in simpler terms
→ measure if 1B model's perplexity drops

Pipeline:
  1. Load top-5 highest perplexity articles
  2. For each: ask 3B model to "explain like I'm 12"
  3. Compute perplexity (1B + 3B) on both original and rewritten versions
  4. Compare before/after
"""

import os, re, time, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler


# ============================================================
# Helpers
# ============================================================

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

    avg_neg = -np.mean(log_probs)
    return np.exp(avg_neg)


def distill_article(model, tokenizer, title, body):
    """Ask 3B model to rewrite the article in simpler language."""

    # Truncate original to fit in context
    snippet = body[:800] if len(body) > 800 else body

    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a patient teacher. Your job is to take complex technical content and rewrite it in simple, clear language that a beginner can understand. Use analogies, examples, and shorter sentences. Keep all the key information but spread it out with explanations.

Output ONLY the rewritten text, nothing else.<|eot_id|><|start_header_id|>user<|end_header_id|>
Please rewrite this article in simple language with explanations and analogies:

---
Title: {title}

{snippet}
---<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

    sampler = make_sampler(temp=0.7)
    response = generate(model, tokenizer, prompt=prompt, max_tokens=512, sampler=sampler, verbose=False)
    return response.strip()


# ============================================================
# Main Pipeline
# ============================================================

def main():
    print("=" * 60)
    print("  Knowledge Distillation Pipeline")
    print("  High-perplexity → Simple rewrite → Verify")
    print("=" * 60)

    # Load ranking to find top articles
    wiki_dir = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"
    ranking_path = os.path.expanduser(
        "~/Library/Mobile Documents/com~apple~CloudDocs/Hermes/wiki-epiplexity-ranking.txt"
    )

    # Parse ranking to get top 5 titles
    top_titles = []
    with open(ranking_path, 'r') as f:
        for line in f:
            if len(top_titles) >= 5:
                break
            line = line.strip()
            if line and line[0].isdigit():
                parts = line.split()
                if len(parts) >= 2:
                    title = ' '.join(parts[1:]).split('1B=')[0].strip()
                    # Remove trailing spaces and the 1B=... part
                    title = re.sub(r'\s+', ' ', title).strip()
                    top_titles.append(title)

    print(f"\n  Top 5 articles to distill:")
    for i, t in enumerate(top_titles):
        print(f"    {i+1}. {t}")

    # Load models
    print("\n  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("    1B ready")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("    3B ready")

    # Find and process each article
    all_files = [f for f in os.listdir(wiki_dir) if f.endswith('.md')]

    results = []
    t0 = time.time()

    for i, target_title in enumerate(top_titles):
        # Find matching file
        matched_file = None
        for fname in all_files:
            path = os.path.join(wiki_dir, fname)
            title, body = load_wiki_article(path)
            if title == target_title or target_title in title or title in target_title:
                matched_file = path
                break

        if not matched_file:
            # Fuzzy match
            for fname in all_files:
                path = os.path.join(wiki_dir, fname)
                title, body = load_wiki_article(path)
                # Check if significant overlap
                overlap = len(set(target_title) & set(title))
                if overlap > len(target_title) * 0.5:
                    matched_file = path
                    break

        if not matched_file:
            print(f"\n  ⚠️  Could not find file for: {target_title}")
            continue

        title, body = load_wiki_article(matched_file)
        print(f"\n  [{i+1}/5] {title}  ({len(body)} chars)")

        # Original perplexity
        orig_ppl1 = compute_perplexity(m1, t1, body)
        orig_ppl3 = compute_perplexity(m3, t3, body)
        print(f"    Original: 1B={orig_ppl1:.1f}  3B={orig_ppl3:.1f}  gap={orig_ppl1/max(orig_ppl3,0.1):.2f}x")

        # Distill
        print(f"    Distilling (3B rewriting)...")
        distilled = distill_article(m3, t3, title, body)
        distill_time = 0  # already done inside generate
        print(f"    Rewritten: {len(distilled)} chars")

        # Distilled perplexity
        new_ppl1 = compute_perplexity(m1, t1, distilled)
        new_ppl3 = compute_perplexity(m3, t3, distilled)
        if new_ppl1 is None or new_ppl3 is None:
            print(f"    ⚠️  Rewritten text too short, skipping")
            continue

        print(f"    Distilled: 1B={new_ppl1:.1f}  3B={new_ppl3:.1f}  gap={new_ppl1/max(new_ppl3,0.1):.2f}x")

        reduction_1b = (1 - new_ppl1 / orig_ppl1) * 100 if orig_ppl1 else 0
        reduction_3b = (1 - new_ppl3 / orig_ppl3) * 100 if orig_ppl3 else 0

        print(f"    📉 1B perplexity: {orig_ppl1:.1f} → {new_ppl1:.1f}  ({reduction_1b:+.1f}%)")
        print(f"    📉 3B perplexity: {orig_ppl3:.1f} → {new_ppl3:.1f}  ({reduction_3b:+.1f}%)")

        results.append({
            'title': title,
            'orig_len': len(body),
            'new_len': len(distilled),
            'orig_ppl1': orig_ppl1,
            'orig_ppl3': orig_ppl3,
            'new_ppl1': new_ppl1,
            'new_ppl3': new_ppl3,
            'reduction_1b': reduction_1b,
            'reduction_3b': reduction_3b,
            'original_snippet': body[:200],
            'distilled_snippet': distilled[:200],
        })

    total_time = time.time() - t0
    print(f"\n  Total pipeline time: {total_time:.0f}s")

    if not results:
        print("  No results, aborting.")
        return

    # ========================================================
    # Visualization
    # ========================================================

    # Try to use a CJK font
    cjk_font = None
    for fp_path in [
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/STHeiti Light.ttc',
        '/Library/Fonts/Arial Unicode.ttf',
    ]:
        if os.path.exists(fp_path):
            cjk_font = FontProperties(fname=fp_path)
            break

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    titles_short = [r['title'][:15] for r in results]
    x = np.arange(len(results))

    # (a) Before/After perplexity comparison (1B)
    ax = axes[0]
    w = 0.35
    ax.bar(x - w/2, [r['orig_ppl1'] for r in results], w, color='#e74c3c', alpha=0.8, label='Original (1B)')
    ax.bar(x + w/2, [r['new_ppl1'] for r in results], w, color='#27ae60', alpha=0.8, label='Distilled (1B)')
    ax.set_xticks(x)
    if cjk_font:
        ax.set_xticklabels(titles_short, fontproperties=cjk_font, fontsize=8, rotation=25, ha='right')
    else:
        ax.set_xticklabels(titles_short, fontsize=8, rotation=25, ha='right')
    ax.set_ylabel('Perplexity')
    ax.set_title('(a) 1B Model: Before → After Distillation')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # (b) Before/After perplexity comparison (3B)
    ax = axes[1]
    ax.bar(x - w/2, [r['orig_ppl3'] for r in results], w, color='#3498db', alpha=0.8, label='Original (3B)')
    ax.bar(x + w/2, [r['new_ppl3'] for r in results], w, color='#27ae60', alpha=0.8, label='Distilled (3B)')
    ax.set_xticks(x)
    if cjk_font:
        ax.set_xticklabels(titles_short, fontproperties=cjk_font, fontsize=8, rotation=25, ha='right')
    else:
        ax.set_xticklabels(titles_short, fontsize=8, rotation=25, ha='right')
    ax.set_ylabel('Perplexity')
    ax.set_title('(b) 3B Model: Before → After Distillation')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # (c) Reduction percentage
    ax = axes[2]
    ax.bar(x - w/2, [r['reduction_1b'] for r in results], w, color='#e74c3c', alpha=0.8, label='1B reduction %')
    ax.bar(x + w/2, [r['reduction_3b'] for r in results], w, color='#3498db', alpha=0.8, label='3B reduction %')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xticks(x)
    if cjk_font:
        ax.set_xticklabels(titles_short, fontproperties=cjk_font, fontsize=8, rotation=25, ha='right')
    else:
        ax.set_xticklabels(titles_short, fontsize=8, rotation=25, ha='right')
    ax.set_ylabel('Perplexity Change %')
    ax.set_title('(c) Reduction After Distillation')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        'Knowledge Distillation Experiment\n'
        'High-density Wiki articles rewritten by 3B → measured by 1B & 3B perplexity',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    out_path = os.path.join(out_dir, "wiki-distillation-result.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Plot → {out_path}")

    # Save detailed text report
    report_path = os.path.join(out_dir, "wiki-distillation-report.txt")
    with open(report_path, 'w') as f:
        f.write("Knowledge Distillation Report\n")
        f.write("=" * 70 + "\n\n")

        avg_red_1b = np.mean([r['reduction_1b'] for r in results])
        avg_red_3b = np.mean([r['reduction_3b'] for r in results])

        f.write(f"Average 1B perplexity reduction: {avg_red_1b:.1f}%\n")
        f.write(f"Average 3B perplexity reduction: {avg_red_3b:.1f}%\n\n")

        for r in results:
            f.write(f"{'─' * 70}\n")
            f.write(f"Title: {r['title']}\n")
            f.write(f"Original length: {r['orig_len']} chars → Distilled: {r['new_len']} chars\n")
            f.write(f"1B perplexity: {r['orig_ppl1']:.1f} → {r['new_ppl1']:.1f}  ({r['reduction_1b']:+.1f}%)\n")
            f.write(f"3B perplexity: {r['orig_ppl3']:.1f} → {r['new_ppl3']:.1f}  ({r['reduction_3b']:+.1f}%)\n\n")
            f.write(f"--- ORIGINAL (first 300 chars) ---\n{r['original_snippet']}\n\n")
            f.write(f"--- DISTILLED (first 300 chars) ---\n{r['distilled_snippet']}\n\n")

    print(f"  ✅ Report → {report_path}")

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"  SUMMARY")
    print(f"{'=' * 60}")
    avg_red_1b = np.mean([r['reduction_1b'] for r in results])
    avg_red_3b = np.mean([r['reduction_3b'] for r in results])
    print(f"  Average 1B perplexity reduction: {avg_red_1b:+.1f}%")
    print(f"  Average 3B perplexity reduction: {avg_red_3b:+.1f}%")
    for r in results:
        print(f"  {r['title'][:25]:25s}  1B: {r['orig_ppl1']:.0f}→{r['new_ppl1']:.0f} ({r['reduction_1b']:+.0f}%)  3B: {r['orig_ppl3']:.0f}→{r['new_ppl3']:.0f} ({r['reduction_3b']:+.0f}%)")


if __name__ == "__main__":
    main()
