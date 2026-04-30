"""
Phase 3 v2: 30 Articles — incremental save, 3B judge, 8B only for final validation
====================================================================================
Key optimization: save after each article, use 3B for bulk judging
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


OUT_DIR = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
CHECKPOINT = os.path.join(OUT_DIR, "phase3-checkpoint.json")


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


def ask(model, tokenizer, sys, user, max_tokens=300, temp=0.3):
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{sys}<|eot_id|><|start_header_id|>user<|end_header_id|>\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    sampler = make_sampler(temp=temp)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False).strip()


def distill(m, t, strat, title, body):
    s = body[:800]
    if strat == 'A':
        return ask(m, t, "Rewrite in simple language with analogies. Keep ALL facts. Output ONLY text.",
                   f"Title: {title}\n\n{s}", 600, 0.7)
    elif strat == 'B':
        return ask(m, t, "Rewrite sentence by sentence. Same structure. Only replace uncommon words. No new content. Output ONLY text.",
                   f"Title: {title}\n\n{s}", 500, 0.3)
    elif strat == 'C':
        return ask(m, t, "Keep text UNCHANGED. After each paragraph add [NOTE: ...] explaining concepts. Output original+annotations.",
                   f"Title: {title}\n\n{s}", 700, 0.3)


def gen_qa(m, t, title, body):
    return ask(m, t,
        "Generate 5 factual questions with verifiable answers from this text. Format:\nQ1: question? || A1: answer",
        f"Title: {title}\n\n{body[:600]}", 400, 0.3)


def parse_qa(text):
    pairs = []
    for line in text.split('\n'):
        if '||' in line and 'Q' in line[:5]:
            parts = line.split('||')
            if len(parts) == 2:
                q = re.sub(r'^Q\d+\s*:\s*', '', parts[0].strip())
                a = re.sub(r'^A\d+\s*:\s*', '', parts[1].strip())
                if q and a:
                    pairs.append((q, a))
    return pairs


def answer_q(m, t, text, qa):
    qs = '\n'.join([f"Q{i+1}: {q}" for i, (q, _) in enumerate(qa)])
    return ask(m, t, "Answer based ONLY on text. Format: A1: answer per line.",
               f"TEXT:\n{text}\n\n{qs}", 250, 0.3)


def score(jm, jt, qa, ans_text):
    prompt = ""
    for i, (q, ca) in enumerate(qa):
        given = "N/A"
        for line in ans_text.split('\n'):
            match = re.match(rf'^A{i+1}\s*:\s*(.+)', line.strip(), re.IGNORECASE)
            if match:
                given = match.group(1).strip()
                break
        prompt += f"Q{i+1}: {q}\nCorrect: {ca}\nGiven: {given}\n\n"
    result = ask(jm, jt, "Score each: 2=correct 1=partial 0=wrong. Output ONLY S1:2 S2:1 etc.", prompt, 80, 0.1)
    scores = []
    for i in range(len(qa)):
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


def main():
    print("=" * 60)
    print("  Phase 3 v2: 30 Articles (incremental save)")
    print("=" * 60)

    wiki_dir = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"
    ranking_path = os.path.join(OUT_DIR, "wiki-epiplexity-ranking.txt")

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

    # Load articles and match to ranking
    all_files = [f for f in os.listdir(wiki_dir) if f.endswith('.md')]
    articles = []
    for t in ranked:
        for fname in all_files:
            path = os.path.join(wiki_dir, fname)
            title, body = load_wiki_article(path)
            if title == t or t in title or title in t:
                articles.append((title, body))
                break

    # Stratify: top 30 = high, 31-100 = mid, 101+ = low
    np.random.seed(42)
    high = articles[:10]
    mid_pool = articles[30:100]
    low_pool = articles[100:]

    mid_idx = np.random.choice(len(mid_pool), min(10, len(mid_pool)), replace=False) if mid_pool else []
    low_idx = np.random.choice(len(low_pool), min(10, len(low_pool)), replace=False) if low_pool else []

    mid = [mid_pool[i] for i in mid_idx]
    low = [low_pool[i] for i in low_idx]

    sample = high + mid + low
    tiers = ['high']*len(high) + ['mid']*len(mid) + ['low']*len(low)

    print(f"  High: {len(high)}, Mid: {len(mid)}, Low: {len(low)}, Total: {len(sample)}")

    # Load checkpoint
    completed = {}
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as f:
            saved = json.load(f)
        for item in saved:
            completed[item['title']] = item
        print(f"  Loaded {len(completed)} completed articles from checkpoint")

    # Load models
    print("  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("  Models ready (1B reader + 3B writer/judge)")

    t0 = time.time()

    for idx, ((title, body), tier) in enumerate(zip(sample, tiers)):
        if title in completed:
            print(f"  [{idx+1}/{len(sample)}] {title} — already done, skipping")
            continue

        print(f"\n  [{idx+1}/{len(sample)}] {title} ({len(body)} chars) [{tier}]")

        orig_ppl = compute_perplexity(m1, t1, body)
        if orig_ppl is None:
            continue

        qa_raw = gen_qa(m3, t3, title, body)
        qa_pairs = parse_qa(qa_raw)
        if len(qa_pairs) < 3:
            print(f"    Only {len(qa_pairs)} QA, skip")
            continue

        # Distill 3 strategies
        distilled = {}
        for s in ['A', 'B', 'C']:
            text = distill(m3, t3, s, title, body)
            ppl = compute_perplexity(m1, t1, text)
            distilled[s] = {'text': text, 'ppl': ppl}

        # Score each version
        versions = {'original': body}
        for s in ['A', 'B', 'C']:
            versions[f'distill_{s}'] = distilled[s]['text']

        version_scores = {}
        version_ppl = {'original': orig_ppl}
        for s in ['A', 'B', 'C']:
            version_ppl[f'distill_{s}'] = distilled[s]['ppl']

        for vname, vtext in versions.items():
            ans = answer_q(m1, t1, vtext, qa_pairs)
            sc = score(m3, t3, qa_pairs, ans)
            total = sum(sc)
            max_p = len(qa_pairs) * 2
            version_scores[vname] = {'scores': sc, 'total': total, 'max': max_p}

        score_str = ' | '.join([f"{v}:{version_scores[v]['total']}/{version_scores[v]['max']}" for v in ['original','distill_A','distill_B','distill_C']])
        ppl_str = f"PPL {orig_ppl:.0f}"
        for s in ['A','B','C']:
            k = f'distill_{s}'
            if version_ppl[k]:
                ppl_str += f" →{s}:{version_ppl[k]:.0f}"
        print(f"    {ppl_str}")
        print(f"    QA: {score_str}")

        # Save incrementally
        item = {
            'title': title,
            'tier': tier,
            'orig_len': len(body),
            'orig_ppl': orig_ppl,
            'ppl': {k: v for k, v in version_ppl.items()},
            'scores': {k: v for k, v in version_scores.items()},
            'n_q': len(qa_pairs),
        }
        completed[title] = item

        all_items = list(completed.values())
        with open(CHECKPOINT, 'w') as f:
            json.dump(all_items, f, ensure_ascii=False, indent=2)

        elapsed = time.time() - t0
        done = len(completed)
        remaining = len(sample) - done
        rate = elapsed / max(done, 1)
        print(f"    [{done}/{len(sample)}] {elapsed:.0f}s elapsed, ~{rate*remaining:.0f}s remaining")

    # Load final results
    with open(CHECKPOINT) as f:
        results = json.load(f)

    total_time = time.time() - t0
    print(f"\n  Total: {len(results)} articles in {total_time:.0f}s ({total_time/60:.1f} min)")

    # ========================================================
    # Analysis
    # ========================================================

    versions_list = ['original', 'distill_A', 'distill_B', 'distill_C']
    vlabels = {'original': 'Original', 'distill_A': 'A: Plain', 'distill_B': 'B: Sentence', 'distill_C': 'C: Annotated'}
    vcolors = {'original': '#e74c3c', 'distill_A': '#27ae60', 'distill_B': '#3498db', 'distill_C': '#f39c12'}

    print(f"\n{'=' * 70}")
    print(f"  PHASE 3 RESULTS ({len(results)} articles)")
    print(f"{'=' * 70}")

    # Overall
    print(f"\n  Overall:")
    for v in versions_list:
        t = sum(r['scores'][v]['total'] for r in results)
        m = sum(r['scores'][v]['max'] for r in results)
        print(f"    {vlabels[v]:20s}  {t}/{m}  ({t/m*100:.1f}%)")

    # By tier
    for tier in ['high', 'mid', 'low']:
        tr = [r for r in results if r['tier'] == tier]
        if not tr:
            continue
        print(f"\n  {tier.upper()} ({len(tr)} articles):")
        for v in versions_list:
            t = sum(r['scores'][v]['total'] for r in tr)
            m = sum(r['scores'][v]['max'] for r in tr)
            print(f"    {vlabels[v]:20s}  {t}/{m}  ({t/m*100:.1f}%)")

    # Wins
    wins = {v: 0 for v in versions_list}
    for r in results:
        best = max(r['scores'][v]['total'] for v in versions_list)
        ws = [v for v in versions_list if r['scores'][v]['total'] == best]
        if len(ws) == 1:
            wins[ws[0]] += 1
    print(f"\n  Solo wins:")
    for v in versions_list:
        print(f"    {vlabels[v]:20s}  {wins[v]}")

    # ========================================================
    # Plot
    # ========================================================

    cjk_font = None
    for fp in ['/System/Library/Fonts/PingFang.ttc']:
        if os.path.exists(fp):
            cjk_font = FontProperties(fname=fp)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # (a) Overall
    ax = axes[0, 0]
    names = [vlabels[v] for v in versions_list]
    pcts = [sum(r['scores'][v]['total'] for r in results) / sum(r['scores'][v]['max'] for r in results) * 100 for v in versions_list]
    cols = [vcolors[v] for v in versions_list]
    bars = ax.bar(names, pcts, color=cols, alpha=0.85)
    for b, p in zip(bars, pcts):
        ax.annotate(f'{p:.0f}%', xy=(b.get_x()+b.get_width()/2, b.get_height()+1), ha='center', fontsize=11, fontweight='bold')
    ax.set_ylabel('QA Score (%)')
    ax.set_ylim(0, 110)
    ax.set_title(f'(a) Overall ({len(results)} articles)')
    ax.grid(True, alpha=0.3, axis='y')

    # (b) By tier
    ax = axes[0, 1]
    for vi, v in enumerate(versions_list):
        vals = []
        for tier in ['high', 'mid', 'low']:
            tr = [r for r in results if r['tier'] == tier]
            if tr:
                vals.append(sum(r['scores'][v]['total'] for r in tr) / sum(r['scores'][v]['max'] for r in tr) * 100)
            else:
                vals.append(0)
        ax.bar(np.arange(3) + (vi-1.5)*0.2, vals, 0.18, color=vcolors[v], alpha=0.85, label=vlabels[v])
    ax.set_xticks(range(3))
    ax.set_xticklabels(['High PPL', 'Mid PPL', 'Low PPL'])
    ax.set_ylabel('QA Score (%)')
    ax.set_ylim(0, 110)
    ax.set_title('(b) By Density Tier')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    # (c) Box plot
    ax = axes[1, 0]
    box_data = [[r['scores'][v]['total']/r['scores'][v]['max']*100 for r in results] for v in versions_list]
    bp = ax.boxplot(box_data, labels=[vlabels[v][:10] for v in versions_list], patch_artist=True)
    for patch, v in zip(bp['boxes'], versions_list):
        patch.set_facecolor(vcolors[v])
        patch.set_alpha(0.6)
    ax.set_ylabel('QA Score (%)')
    ax.set_title('(c) Score Distribution')
    ax.grid(True, alpha=0.3, axis='y')

    # (d) Wins
    ax = axes[1, 1]
    ax.bar([vlabels[v][:15] for v in versions_list], [wins[v] for v in versions_list],
           color=[vcolors[v] for v in versions_list], alpha=0.85)
    ax.set_ylabel('Solo Wins')
    ax.set_title('(d) Solo Wins')
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'Phase 3: {len(results)} Articles × 3 Distillation Strategies', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "phase3-expanded-results.png"), dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Plot saved")


if __name__ == "__main__":
    main()
