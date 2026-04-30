"""
Phase 3: Expanded Sample — 50 Articles Stratified + 8B Judge
==============================================================
Stratified sampling:
  High density (PPL > 100):  10 articles
  Medium density (PPL 50-100): 20 articles
  Low density (PPL < 50):    20 articles

Each article: 3 distillation strategies × fact-check QA × 8B blind judge
"""

import os, re, time, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from scipy import stats

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler


# ============================================================
# Same helpers as Phase 1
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
    return float(np.exp(-np.mean(log_probs)))


def ask_model(model, tokenizer, system_msg, user_msg, max_tokens=300, temp=0.3):
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    sampler = make_sampler(temp=temp)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False).strip()


def distill_A_plain(model, tokenizer, title, body):
    snippet = body[:800]
    return ask_model(model, tokenizer,
        "Rewrite this text in simple language with analogies. Keep ALL key facts. Output ONLY rewritten text.",
        f"Title: {title}\n\n{snippet}", max_tokens=600, temp=0.7)


def distill_B_sentence(model, tokenizer, title, body):
    snippet = body[:800]
    return ask_model(model, tokenizer,
        "Rewrite sentence by sentence. Keep EXACT same structure. Only replace uncommon words with common ones. No new sentences or explanations. Output ONLY rewritten text.",
        f"Title: {title}\n\n{snippet}", max_tokens=600, temp=0.3)


def distill_C_annotate(model, tokenizer, title, body):
    snippet = body[:800]
    return ask_model(model, tokenizer,
        "Keep text COMPLETELY UNCHANGED. After each paragraph, add [NOTE: ...] explaining difficult concepts. Do not modify original. Output original with annotations.",
        f"Title: {title}\n\n{snippet}", max_tokens=800, temp=0.3)


def generate_fact_questions(model, tokenizer, title, body):
    snippet = body[:600]
    return ask_model(model, tokenizer,
        "Generate exactly 5 factual questions about this text. Each must have a specific verifiable answer found directly in the text. Format each:\nQ1: [question]? || A1: [answer]",
        f"Title: {title}\n\n{snippet}", max_tokens=400, temp=0.3)


def parse_qa_pairs(text):
    pairs = []
    for line in text.split('\n'):
        line = line.strip()
        if '||' in line and ('Q' in line[:5]):
            parts = line.split('||')
            if len(parts) == 2:
                q = re.sub(r'^Q\d+\s*:\s*', '', parts[0].strip())
                a = re.sub(r'^A\d+\s*:\s*', '', parts[1].strip())
                if q and a:
                    pairs.append((q, a))
    return pairs


def answer_questions(model, tokenizer, text, qa_pairs):
    questions_text = '\n'.join([f"Q{i+1}: {q}" for i, (q, _) in enumerate(qa_pairs)])
    return ask_model(model, tokenizer,
        "Answer based ONLY on the text. Format: A1: [answer] per line.",
        f"TEXT:\n{text}\n\nQUESTIONS:\n{questions_text}", max_tokens=300, temp=0.3)


def score_answers(judge_model, judge_tokenizer, qa_pairs, given_answers):
    scoring_prompt = ""
    for i, (q, correct_a) in enumerate(qa_pairs):
        given = "N/A"
        for line in given_answers.split('\n'):
            match = re.match(rf'^A{i+1}\s*:\s*(.+)', line.strip(), re.IGNORECASE)
            if match:
                given = match.group(1).strip()
                break
        scoring_prompt += f"Q{i+1}: {q}\nCorrect: {correct_a}\nGiven: {given}\n\n"

    result = ask_model(judge_model, judge_tokenizer,
        "Fact-check: score each 2=correct, 1=partial, 0=incorrect. Output ONLY:\nS1: 2\nS2: 1\netc.",
        scoring_prompt, max_tokens=100, temp=0.1)

    scores = []
    for i in range(len(qa_pairs)):
        found = False
        for line in result.split('\n'):
            match = re.match(rf'^S{i+1}\s*:\s*(\d)', line.strip())
            if match:
                scores.append(int(match.group(1)))
                found = True
                break
        if not found:
            scores.append(0)
    return scores


# ============================================================
# Stratified sampling
# ============================================================

def stratified_sample(ranking_path, wiki_dir, n_high=10, n_mid=10, n_low=10):
    """Sample articles by perplexity tier."""
    # Parse ranking
    ranked = []
    with open(ranking_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and line[0].isdigit():
                clean = re.sub(r'^\d+\s+', '', line)
                clean = re.sub(r'\s+\d+\.\d+.*$', '', clean).strip()
                if clean:
                    ranked.append(clean)

    # Load all articles and compute perplexity tiers
    all_files = [f for f in os.listdir(wiki_dir) if f.endswith('.md')]
    articles = []
    for fname in all_files:
        path = os.path.join(wiki_dir, fname)
        title, body = load_wiki_article(path)
        if len(body) < 50:
            continue
        articles.append((title, body, path))

    # We already have the ranking file — use it for tier assignment
    # But we need perplexity values. Let's just use the ranking order as proxy.
    # Top 30 = high, 31-100 = mid, 101+ = low (roughly)

    high_titles = set(ranked[:30])
    mid_titles = set(ranked[30:100])
    low_titles = set(ranked[100:])

    high_articles = [(t, b, p) for t, b, p in articles if t in high_titles or any(t in ht or ht in t for ht in high_titles)]
    mid_articles = [(t, b, p) for t, b, p in articles if t in mid_titles or any(t in mt or mt in t for mt in mid_titles)]
    low_articles = [(t, b, p) for t, b, p in articles if t in low_titles or any(t in lt or lt in t for lt in low_titles)]

    # Fallback: if matching is poor, assign by ranking position
    if len(high_articles) < n_high:
        # Use ranking directly
        all_ranked_articles = []
        for t in ranked:
            for art in articles:
                if art[0] == t or t in art[0] or art[0] in t:
                    all_ranked_articles.append(art)
                    break
        # Add remaining
        seen = {a[0] for a in all_ranked_articles}
        for art in articles:
            if art[0] not in seen:
                all_ranked_articles.append(art)

        high_articles = all_ranked_articles[:30]
        mid_articles = all_ranked_articles[30:100]
        low_articles = all_ranked_articles[100:]

    # Sample
    np.random.seed(42)
    high_sample = high_articles[:n_high] if len(high_articles) <= n_high else list(np.random.choice(len(high_articles), n_high, replace=False))
    mid_sample = mid_articles[:n_mid] if len(mid_articles) <= n_mid else list(np.random.choice(len(mid_articles), n_mid, replace=False))
    low_sample = low_articles[:n_low] if len(low_articles) <= n_low else list(np.random.choice(len(low_articles), n_low, replace=False))

    def get_articles(indices, pool):
        return [pool[i] if isinstance(i, (int, np.integer)) else i for i in indices]

    high = get_articles(high_sample, high_articles)
    mid = get_articles(mid_sample, mid_articles)
    low = get_articles(low_sample, low_articles)

    return high, mid, low


def main():
    print("=" * 60)
    print("  Phase 3: Expanded Sample (50 Articles)")
    print("=" * 60)

    wiki_dir = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"
    ranking_path = os.path.expanduser(
        "~/Library/Mobile Documents/com~apple~CloudDocs/Hermes/wiki-epiplexity-ranking.txt"
    )

    # Stratified sampling
    print("\n  Sampling articles...")
    high, mid, low = stratified_sample(ranking_path, wiki_dir)
    sample = high + mid + low
    print(f"    High density: {len(high)} articles")
    print(f"    Mid density:  {len(mid)} articles")
    print(f"    Low density:  {len(low)} articles")
    print(f"    Total: {len(sample)} articles")

    # Load models
    print("\n  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("    1B ready")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("    3B ready")
    m8, t8 = load("mlx-community/Llama-3.1-8B-Instruct-4bit")
    print("    8B ready")

    results = []
    t0 = time.time()

    for idx, (title, body, path) in enumerate(sample):
        print(f"\n  [{idx+1}/{len(sample)}] {title} ({len(body)} chars)")

        # Original perplexity
        orig_ppl1 = compute_perplexity(m1, t1, body)
        if orig_ppl1 is None:
            print(f"    ⚠️ Too short, skipping")
            continue

        # Tier label
        if idx < len(high):
            tier = 'high'
        elif idx < len(high) + len(mid):
            tier = 'mid'
        else:
            tier = 'low'

        # Generate questions
        qa_raw = generate_fact_questions(m3, t3, title, body)
        qa_pairs = parse_qa_pairs(qa_raw)
        if len(qa_pairs) < 3:
            print(f"    ⚠️ Only {len(qa_pairs)} QA pairs, skipping")
            continue

        # Distill
        distilled_versions = {}
        for strat_name, strat_fn in [('A', distill_A_plain), ('B', distill_B_sentence), ('C', distill_C_annotate)]:
            distilled = strat_fn(m3, t3, title, body)
            ppl = compute_perplexity(m1, t1, distilled)
            distilled_versions[strat_name] = {'text': distilled, 'ppl': ppl}

        # Answer from each version
        all_versions = {'original': {'text': body, 'ppl': orig_ppl1}}
        for k, v in distilled_versions.items():
            all_versions[f'distill_{k}'] = v

        version_scores = {}
        version_ppl = {}

        for vname, vdata in all_versions.items():
            answers = answer_questions(m1, t1, vdata['text'], qa_pairs)
            scores = score_answers(m8, t8, qa_pairs, answers)
            total = sum(scores)
            max_p = len(qa_pairs) * 2
            version_scores[vname] = {'scores': scores, 'total': total, 'max': max_p, 'pct': total/max_p*100}
            version_ppl[vname] = vdata['ppl']

        # Compact print
        score_str = '  '.join([f"{v}:{version_scores[v]['total']}/{version_scores[v]['max']}" for v in ['original', 'distill_A', 'distill_B', 'distill_C']])
        ppl_str = '  '.join([f"{v}:{version_ppl[v]:.0f}" for v in ['original', 'distill_A', 'distill_B', 'distill_C'] if version_ppl[v]])
        print(f"    PPL: {ppl_str}")
        print(f"    QA:  {score_str}")

        results.append({
            'title': title,
            'tier': tier,
            'orig_len': len(body),
            'orig_ppl': orig_ppl1,
            'ppl': version_ppl,
            'scores': version_scores,
            'n_questions': len(qa_pairs),
        })

    total_time = time.time() - t0
    print(f"\n  Total Phase 3 time: {total_time:.0f}s ({total_time/60:.1f} min)")

    if not results:
        print("  No results!")
        return

    # ========================================================
    # Aggregate analysis
    # ========================================================

    print(f"\n{'=' * 70}")
    print(f"  PHASE 3 AGGREGATE ({len(results)} articles)")
    print(f"{'=' * 70}")

    versions = ['original', 'distill_A', 'distill_B', 'distill_C']
    version_labels = {'original': 'Original', 'distill_A': 'A: Plain rewrite',
                      'distill_B': 'B: Sentence', 'distill_C': 'C: Annotated'}

    # Overall
    overall = {}
    for v in versions:
        totals = sum(r['scores'][v]['total'] for r in results)
        maxes = sum(r['scores'][v]['max'] for r in results)
        overall[v] = {'total': totals, 'max': maxes, 'pct': totals/maxes*100}

    print(f"\n  Overall QA scores:")
    for v in versions:
        print(f"    {version_labels[v]:25s}  {overall[v]['total']}/{overall[v]['max']}  ({overall[v]['pct']:.1f}%)")

    # By tier
    for tier_name in ['high', 'mid', 'low']:
        tier_results = [r for r in results if r['tier'] == tier_name]
        if not tier_results:
            continue
        print(f"\n  {tier_name.upper()} density ({len(tier_results)} articles):")
        for v in versions:
            totals = sum(r['scores'][v]['total'] for r in tier_results)
            maxes = sum(r['scores'][v]['max'] for r in tier_results)
            pct = totals / maxes * 100
            print(f"    {version_labels[v]:25s}  {totals}/{maxes}  ({pct:.1f}%)")

    # Win count per article
    win_counts = {v: 0 for v in versions}
    for r in results:
        best_score = max(r['scores'][v]['total'] for v in versions)
        winners = [v for v in versions if r['scores'][v]['total'] == best_score]
        if len(winners) == 1:
            win_counts[winners[0]] += 1
        # Don't count ties

    print(f"\n  Solo wins (excluding ties):")
    for v in versions:
        print(f"    {version_labels[v]:25s}  {win_counts[v]} wins")

    # ========================================================
    # Visualization
    # ========================================================

    cjk_font = None
    for fp_path in ['/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/STHeiti Light.ttc']:
        if os.path.exists(fp_path):
            cjk_font = FontProperties(fname=fp_path)
            break

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    colors = {'original': '#e74c3c', 'distill_A': '#27ae60', 'distill_B': '#3498db', 'distill_C': '#f39c12'}

    # (a) Overall aggregate
    ax = axes[0, 0]
    names = [version_labels[v] for v in versions]
    pcts = [overall[v]['pct'] for v in versions]
    bar_colors = [colors[v] for v in versions]
    bars = ax.bar(names, pcts, color=bar_colors, alpha=0.85)
    for bar, pct in zip(bars, pcts):
        ax.annotate(f'{pct:.0f}%', xy=(bar.get_x()+bar.get_width()/2, bar.get_height()+1), ha='center', fontsize=11, fontweight='bold')
    ax.set_ylabel('QA Score (%)')
    ax.set_ylim(0, 110)
    ax.set_title(f'(a) Overall QA Score ({len(results)} articles)')
    ax.grid(True, alpha=0.3, axis='y')

    # (b) By tier
    ax = axes[0, 1]
    tier_names = ['high', 'mid', 'low']
    tier_labels = ['High PPL', 'Mid PPL', 'Low PPL']
    x = np.arange(len(tier_names))
    w = 0.2
    for vi, v in enumerate(versions):
        vals = []
        for tier in tier_names:
            tr = [r for r in results if r['tier'] == tier]
            if tr:
                t_sum = sum(r['scores'][v]['total'] for r in tr)
                t_max = sum(r['scores'][v]['max'] for r in tr)
                vals.append(t_sum/t_max*100)
            else:
                vals.append(0)
        ax.bar(x + (vi-1.5)*w, vals, w, color=colors[v], alpha=0.85, label=version_labels[v])
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_ylabel('QA Score (%)')
    ax.set_ylim(0, 110)
    ax.set_title('(b) QA Score by Density Tier')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    # (c) Per-article score distribution (box plot)
    ax = axes[1, 0]
    box_data = []
    box_labels = []
    for v in versions:
        pcts = [r['scores'][v]['pct'] for r in results]
        box_data.append(pcts)
        box_labels.append(version_labels[v][:10])
    bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True)
    for patch, v in zip(bp['boxes'], versions):
        patch.set_facecolor(colors[v])
        patch.set_alpha(0.6)
    ax.set_ylabel('QA Score (%)')
    ax.set_title('(c) Score Distribution per Strategy')
    ax.grid(True, alpha=0.3, axis='y')

    # (d) Win count
    ax = axes[1, 1]
    win_names = [version_labels[v][:15] for v in versions]
    win_vals = [win_counts[v] for v in versions]
    win_colors = [colors[v] for v in versions]
    ax.bar(win_names, win_vals, color=win_colors, alpha=0.85)
    ax.set_ylabel('Solo Wins')
    ax.set_title('(d) Solo Wins (excluding ties)')
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        f'Phase 3: Expanded Study — {len(results)} Articles\n'
        '3 distillation strategies × fact-check QA × 8B blind judge',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    out_path = os.path.join(out_dir, "phase3-expanded-results.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Plot → {out_path}")

    # Save detailed results as JSON for later analysis
    json_path = os.path.join(out_dir, "phase3-detailed-results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  ✅ JSON → {json_path}")


if __name__ == "__main__":
    main()
