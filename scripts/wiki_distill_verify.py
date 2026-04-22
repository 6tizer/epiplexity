"""
Distillation Verification: True Learning or Water Dilution?
============================================================
Pipeline:
  1. Take the distilled (long, simple) versions
  2. Extract core knowledge only (strip analogies, transitions, filler)
  3. Measure perplexity on the extracted core
  4. Compare: Original → Distilled → Core-extracted

If core perplexity stays low = true distillation
If core perplexity bounces back = just water dilution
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
    """Ask 3B model to rewrite in simple language."""
    snippet = body[:800] if len(body) > 800 else body
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a patient teacher. Rewrite complex technical content in simple, clear language with analogies and examples. Keep all key information but spread it out. Output ONLY the rewritten text.<|eot_id|><|start_header_id|>user<|end_header_id|>
Rewrite in simple language:

Title: {title}

{snippet}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    sampler = make_sampler(temp=0.7)
    response = generate(model, tokenizer, prompt=prompt, max_tokens=600, sampler=sampler, verbose=False)
    return response.strip()


def extract_core(model, tokenizer, title, distilled_text):
    """Ask 3B model to extract ONLY the hard knowledge, no filler."""
    # Take distilled text, truncate if very long
    snippet = distilled_text[:1200] if len(distilled_text) > 1200 else distilled_text
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a precise knowledge extractor. Given an educational text, extract ONLY the hard facts, definitions, and technical claims. Remove ALL analogies, examples, metaphors, transitional phrases, and explanatory filler. Output dense, factual bullet points. No padding.<|eot_id|><|start_header_id|>user<|end_header_id|>
Extract the core knowledge from this text. Remove all analogies, examples, and filler. Keep only hard facts and claims:

Title: {title}

{snippet}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    sampler = make_sampler(temp=0.3)  # Low temp for precise extraction
    response = generate(model, tokenizer, prompt=prompt, max_tokens=400, sampler=sampler, verbose=False)
    return response.strip()


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Verification: True Distillation or Water Dilution?")
    print("=" * 60)

    wiki_dir = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"
    ranking_path = os.path.expanduser(
        "~/Library/Mobile Documents/com~apple~CloudDocs/Hermes/wiki-epiplexity-ranking.txt"
    )

    # Parse top 5 titles
    top_titles = []
    with open(ranking_path, 'r') as f:
        for line in f:
            if len(top_titles) >= 5:
                break
            line = line.strip()
            if line and line[0].isdigit():
                # Remove rank number and trailing metrics
                clean = re.sub(r'^\d+\s+', '', line)
                clean = re.sub(r'\s+\d+\.\d+.*$', '', clean)
                clean = clean.strip()
                if clean:
                    top_titles.append(clean)

    print(f"\n  Articles:")
    for i, t in enumerate(top_titles):
        print(f"    {i+1}. {t}")

    # Load models
    print("\n  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("    1B ready")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("    3B ready")

    all_files = [f for f in os.listdir(wiki_dir) if f.endswith('.md')]

    results = []
    t0 = time.time()

    for i, target_title in enumerate(top_titles):
        # Find file
        matched_file = None
        for fname in all_files:
            path = os.path.join(wiki_dir, fname)
            title, body = load_wiki_article(path)
            if title == target_title or target_title in title or title in target_title:
                matched_file = path
                break

        if not matched_file:
            for fname in all_files:
                path = os.path.join(wiki_dir, fname)
                title, body = load_wiki_article(path)
                overlap = len(set(target_title) & set(title))
                if overlap > len(target_title) * 0.5:
                    matched_file = path
                    break

        if not matched_file:
            print(f"\n  ⚠️  Not found: {target_title}")
            continue

        title, body = load_wiki_article(matched_file)
        print(f"\n  [{i+1}/5] {title}")

        # === Step 1: Original perplexity ===
        orig_ppl1 = compute_perplexity(m1, t1, body)
        orig_ppl3 = compute_perplexity(m3, t3, body)
        print(f"    Original:      {len(body):5d} chars  1B={orig_ppl1:6.1f}  3B={orig_ppl3:6.1f}")

        # === Step 2: Distill (rewrite simply) ===
        print(f"    Distilling...")
        distilled = distill_article(m3, t3, title, body)
        distill_ppl1 = compute_perplexity(m1, t1, distilled)
        distill_ppl3 = compute_perplexity(m3, t3, distilled)
        print(f"    Distilled:     {len(distilled):5d} chars  1B={distill_ppl1:6.1f}  3B={distill_ppl3:6.1f}")

        # === Step 3: Extract core knowledge (strip filler) ===
        print(f"    Extracting core...")
        core = extract_core(m3, t3, title, distilled)
        core_ppl1 = compute_perplexity(m1, t1, core)
        core_ppl3 = compute_perplexity(m3, t3, core)
        print(f"    Core-only:     {len(core):5d} chars  1B={core_ppl1:6.1f}  3B={core_ppl3:6.1f}")

        # Diagnosis
        if core_ppl1 is not None and orig_ppl1 is not None:
            bounce_1b = core_ppl1 / distill_ppl1 if distill_ppl1 else 0
            vs_orig_1b = core_ppl1 / orig_ppl1 if orig_ppl1 else 0
            if bounce_1b > 3.0:
                verdict = "WATER DILUTION (perplexity bounced back hard)"
            elif vs_orig_1b < 0.5:
                verdict = "TRUE DISTILLATION (core is genuinely simpler)"
            else:
                verdict = "MIXED (some distillation, some dilution)"
        else:
            verdict = "INSUFFICIENT DATA"

        print(f"    Verdict: {verdict}")

        results.append({
            'title': title,
            'orig_len': len(body),
            'distill_len': len(distilled),
            'core_len': len(core),
            'orig_ppl1': orig_ppl1,
            'orig_ppl3': orig_ppl3,
            'distill_ppl1': distill_ppl1,
            'distill_ppl3': distill_ppl3,
            'core_ppl1': core_ppl1,
            'core_ppl3': core_ppl3,
            'verdict': verdict,
            'orig_snippet': body[:150],
            'distill_snippet': distilled[:150],
            'core_snippet': core[:150],
        })

    total_time = time.time() - t0
    print(f"\n  Total: {total_time:.0f}s")

    if not results:
        print("  No results.")
        return

    # ========================================================
    # Visualization
    # ========================================================

    cjk_font = None
    for fp_path in [
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/STHeiti Light.ttc',
        '/Library/Fonts/Arial Unicode.ttf',
    ]:
        if os.path.exists(fp_path):
            cjk_font = FontProperties(fname=fp_path)
            break

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    titles_short = [r['title'][:14] for r in results]
    x = np.arange(len(results))

    # (a) 1B perplexity: Original → Distilled → Core
    ax = axes[0]
    w = 0.25
    bars1 = ax.bar(x - w, [r['orig_ppl1'] for r in results], w, color='#e74c3c', alpha=0.85, label='Original')
    bars2 = ax.bar(x,     [r['distill_ppl1'] for r in results], w, color='#27ae60', alpha=0.85, label='Distilled (full)')
    bars3 = ax.bar(x + w, [r['core_ppl1'] for r in results], w, color='#f39c12', alpha=0.85, label='Core only (no filler)')
    ax.set_xticks(x)
    if cjk_font:
        ax.set_xticklabels(titles_short, fontproperties=cjk_font, fontsize=8, rotation=20, ha='right')
    else:
        ax.set_xticklabels(titles_short, fontsize=8, rotation=20, ha='right')
    ax.set_ylabel('Perplexity')
    ax.set_title('(a) 1B Model: Original → Distilled → Core Extracted', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # Annotate core values
    for bar, r in zip(bars3, results):
        height = bar.get_height()
        ax.annotate(f'{r["core_ppl1"]:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=7, fontweight='bold')

    # (b) Length comparison + perplexity ratio
    ax2 = axes[1]

    # Bar for length
    ax2.bar(x - w, [r['orig_len'] for r in results], w, color='#e74c3c', alpha=0.5, label='Original length')
    ax2.bar(x,     [r['distill_len'] for r in results], w, color='#27ae60', alpha=0.5, label='Distilled length')
    ax2.bar(x + w, [r['core_len'] for r in results], w, color='#f39c12', alpha=0.5, label='Core length')
    ax2.set_xticks(x)
    if cjk_font:
        ax2.set_xticklabels(titles_short, fontproperties=cjk_font, fontsize=8, rotation=20, ha='right')
    else:
        ax2.set_xticklabels(titles_short, fontsize=8, rotation=20, ha='right')
    ax2.set_ylabel('Characters')
    ax2.set_title('(b) Text Length: Original → Distilled → Core', fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        'Verification: True Distillation or Water Dilution?\n'
        'Original → Distilled (with filler) → Core knowledge only',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    out_path = os.path.join(out_dir, "wiki-distillation-verification.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Plot → {out_path}")

    # ========================================================
    # Text report
    # ========================================================
    report_path = os.path.join(out_dir, "wiki-distillation-verification.txt")
    with open(report_path, 'w') as f:
        f.write("Distillation Verification Report\n")
        f.write("True Distillation or Water Dilution?\n")
        f.write("=" * 70 + "\n\n")

        for r in results:
            f.write(f"{'─' * 70}\n")
            f.write(f"Title: {r['title']}\n\n")

            f.write(f"  ORIGINAL     ({r['orig_len']:4d} chars):  1B={r['orig_ppl1']:.1f}  3B={r['orig_ppl3']:.1f}\n")
            f.write(f"  DISTILLED    ({r['distill_len']:4d} chars):  1B={r['distill_ppl1']:.1f}  3B={r['distill_ppl3']:.1f}\n")
            f.write(f"  CORE ONLY    ({r['core_len']:4d} chars):  1B={r['core_ppl1']:.1f}  3B={r['core_ppl3']:.1f}\n\n")

            bounce = r['core_ppl1'] / r['distill_ppl1'] if r['distill_ppl1'] else 0
            vs_orig = r['core_ppl1'] / r['orig_ppl1'] if r['orig_ppl1'] else 0
            f.write(f"  Core/Distilled ratio (1B): {bounce:.2f}x  (higher = more dilution effect)\n")
            f.write(f"  Core/Original ratio (1B):  {vs_orig:.2f}x  (lower = genuine simplification)\n")
            f.write(f"  Verdict: {r['verdict']}\n\n")

            f.write(f"  --- ORIGINAL (first 200 chars) ---\n{r['orig_snippet']}\n\n")
            f.write(f"  --- DISTILLED (first 200 chars) ---\n{r['distill_snippet']}\n\n")
            f.write(f"  --- CORE EXTRACTED (first 200 chars) ---\n{r['core_snippet']}\n\n")

    print(f"  ✅ Report → {report_path}")

    # ========================================================
    # Final summary
    # ========================================================
    print(f"\n{'=' * 60}")
    print(f"  VERIFICATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Title':20s}  {'Orig':>5s}  {'Dist':>5s}  {'Core':>5s}  {'Core/Orig':>10s}  Verdict")
    print(f"  {'-' * 75}")
    for r in results:
        vs_orig = r['core_ppl1'] / r['orig_ppl1'] if r['orig_ppl1'] else 0
        print(f"  {r['title'][:20]:20s}  {r['orig_ppl1']:5.0f}  {r['distill_ppl1']:5.0f}  {r['core_ppl1']:5.0f}  {vs_orig:9.2f}x  {r['verdict'][:30]}")


if __name__ == "__main__":
    main()
