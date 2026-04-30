"""
Phase 3 OPTIMIZED: 50 Articles, 2 Strategies, 8B Judge
========================================================
Reduced from 3 to 2 distillation strategies (A-Rewrite + B-Translate)
and batch the judging to save time.
"""

import os, re, time
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler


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
    return np.exp(-np.mean(log_probs))


def ask(model, tokenizer, system_msg, user_msg, max_tokens=300, temp=0.3):
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    sampler = make_sampler(temp=temp)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False).strip()


def distill_rewrite(m, t, title, body):
    s = body[:600] if len(body) > 600 else body
    return ask(m, t, "Rewrite in simple language with analogies. Keep ALL key info. Output rewritten text only.",
               f"Title: {title}\n\n{s}", max_tokens=400, temp=0.7)


def distill_translate(m, t, title, body):
    s = body[:600] if len(body) > 600 else body
    return ask(m, t, "Keep original structure. Only replace jargon with plain language. No extra sentences. Output edited text only.",
               f"Title: {title}\n\n{s}", max_tokens=400, temp=0.3)


def gen_questions(m, t, title, text):
    s = text[:500] if len(text) > 500 else text
    return ask(m, t,
        "Generate 5 factual questions with verifiable answers. Format:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nQ3: ...\nA3: ...\nQ4: ...\nA4: ...\nQ5: ...\nA5: ...",
        f"Title: {title}\n\n{s}", max_tokens=300, temp=0.3)


def answer_qs(m, t, text, qs):
    return ask(m, t,
        "Answer based ONLY on the text. Format:\nA1: ...\nA2: ...\netc. If not found, say 'Not found'.",
        f"TEXT:\n{text}\n\n{qs}\n\nANSWERS:", max_tokens=200, temp=0.2)


def judge_all(m, t, qa_block, ans_dict):
    """Judge all versions in one call to save time."""
    versions_text = ""
    for vname, ans in ans_dict.items():
        versions_text += f"\n--- {vname} ---\n{ans}\n"
    return ask(m, t,
        "For each version, judge each answer as CORRECT, PARTIAL, or WRONG vs the correct answers.\n"
        "Format per version:\n[VersionName] Q1: CORRECT/PARTIAL/WRONG | Q2: ... | Q3: ... | Q4: ... | Q5: ...",
        f"CORRECT ANSWERS:\n{qa_block}\n\n{versions_text}",
        max_tokens=300, temp=0.1)


def parse_judgment_block(text, version_name):
    """Parse judgment for a specific version."""
    scores = []
    # Find the line for this version
    for line in text.split('\n'):
        if version_name in line:
            # Extract all CORRECT/PARTIAL/WRONG from this line
            for token in re.findall(r'(CORRECT|PARTIAL|WRONG)', line, re.IGNORECASE):
                t_upper = token.upper()
                if t_upper == 'CORRECT':
                    scores.append(1.0)
                elif t_upper == 'PARTIAL':
                    scores.append(0.5)
                else:
                    scores.append(0.0)
    return scores


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("  Phase 3: 50-Article Expanded Experiment (Optimized)")
    print("=" * 65)

    wiki_dir = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"
    ranking_path = os.path.expanduser(
        "~/Library/Mobile Documents/com~apple~CloudDocs/Hermes/wiki-epiplexity-ranking.txt"
    )

    # Parse ranking
    ranked = []
    with open(ranking_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and line[0].isdigit():
                clean = re.sub(r'^\d+\s+', '', line)
                clean = re.sub(r'\s+\d+\.\d+.*$', '', clean).strip()
                # Extract ppl1 from the line
                nums = re.findall(r'(\d+\.\d+)', line)
                ppl1 = float(nums[0]) if nums else 0
                if clean:
                    ranked.append({'title': clean, 'ppl1': ppl1})

    # Stratified sample
    high = [a for a in ranked if a['ppl1'] > 100][:10]
    mid = [a for a in ranked if 50 <= a['ppl1'] <= 100][:20]
    low = [a for a in ranked if a['ppl1'] < 50][:20]
    sample = high + mid + low
    print(f"\n  Sample: {len(high)}H + {len(mid)}M + {len(low)}L = {len(sample)}")

    # Load models
    print("  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("    1B")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("    3B")
    m8, t8 = load("mlx-community/Llama-3.1-8B-Instruct-4bit")
    print("    8B")

    all_files = [f for f in os.listdir(wiki_dir) if f.endswith('.md')]

    def find_file(target):
        for fname in all_files:
            path = os.path.join(wiki_dir, fname)
            title, body = load_wiki_article(path)
            if title == target or target in title or title in target:
                return path
        for fname in all_files:
            path = os.path.join(wiki_dir, fname)
            title, body = load_wiki_article(path)
            if len(set(target) & set(title)) > len(target) * 0.4:
                return path
        return None

    results = []
    t0 = time.time()

    for idx, ai in enumerate(sample):
        fp = find_file(ai['title'])
        if not fp:
            continue
        title, body = load_wiki_article(fp)
        if len(body) < 50:
            continue

        density = 'HIGH' if ai['ppl1'] > 100 else 'MID' if ai['ppl1'] >= 50 else 'LOW'

        # Qs
        qa = gen_questions(m3, t3, title, body)
        qs_only = '\n'.join(re.findall(r'Q\d+:.*', qa))

        # Distill
        da = distill_rewrite(m3, t3, title, body)
        db = distill_translate(m3, t3, title, body)

        # 1B answers
        ans_o = answer_qs(m1, t1, body, qs_only)
        ans_a = answer_qs(m1, t1, da, qs_only)
        ans_b = answer_qs(m1, t1, db, qs_only)

        # 8B judge all at once
        j = judge_all(m8, t8, qa, {'Original': ans_o, 'A-Rewrite': ans_a, 'B-Translate': ans_b})

        vs = {}
        for vn in ['Original', 'A-Rewrite', 'B-Translate']:
            sc = parse_judgment_block(j, vn)
            if not sc:
                sc = [0] * 5
            tot = sum(sc)
            mx_p = len(sc) if sc else 5
            pct = (tot / mx_p * 100) if mx_p else 0
            vs[vn] = {'scores': sc, 'total': tot, 'max': mx_p, 'pct': pct}

        results.append({
            'title': title, 'density': density, 'ppl1': ai['ppl1'],
            'orig_len': len(body), 'version_scores': vs,
        })

        elapsed = time.time() - t0
        remaining = elapsed / (idx + 1) * (len(sample) - idx - 1)
        print(f"  [{idx+1}/{len(sample)}] {title[:20]:20s} {density:4s} ppl={ai['ppl1']:5.0f}  "
              f"O={vs['Original']['pct']:3.0f}% A={vs['A-Rewrite']['pct']:3.0f}% B={vs['B-Translate']['pct']:3.0f}%  "
              f"({elapsed:.0f}s, ~{remaining:.0f}s left)")

    total_time = time.time() - t0
    print(f"\n  Done: {len(results)} articles in {total_time:.0f}s")

    if not results:
        return

    # ========================================================
    # Analysis
    # ========================================================
    strategies = ['Original', 'A-Rewrite', 'B-Translate']

    print(f"\n{'=' * 70}")
    print(f"  PHASE 3 RESULTS")
    print(f"{'=' * 70}")

    # Overall
    for s in strategies:
        pcts = [r['version_scores'][s]['pct'] for r in results]
        print(f"  {s:14s}: avg={np.mean(pcts):.1f}%  std={np.std(pcts):.1f}%")

    # By density
    print(f"\n  By density:")
    for d in ['HIGH', 'MID', 'LOW']:
        g = [r for r in results if r['density'] == d]
        if not g:
            continue
        parts = []
        for s in strategies:
            pcts = [r['version_scores'][s]['pct'] for r in g]
            parts.append(f"{s}={np.mean(pcts):.0f}%")
        print(f"    [{d}] n={len(g)} ppl1_avg={np.mean([r['ppl1'] for r in g]):.0f}  {'  '.join(parts)}")

    # Head-to-head
    ow_a = sum(1 for r in results if r['version_scores']['Original']['pct'] > r['version_scores']['A-Rewrite']['pct'])
    dw_a = sum(1 for r in results if r['version_scores']['A-Rewrite']['pct'] > r['version_scores']['Original']['pct'])
    ow_b = sum(1 for r in results if r['version_scores']['Original']['pct'] > r['version_scores']['B-Translate']['pct'])
    dw_b = sum(1 for r in results if r['version_scores']['B-Translate']['pct'] > r['version_scores']['Original']['pct'])
    print(f"\n  Head-to-head:")
    print(f"    vs A-Rewrite:   Orig wins {ow_a}  Dist wins {dw_a}  Tie {len(results)-ow_a-dw_a}")
    print(f"    vs B-Translate: Orig wins {ow_b}  Dist wins {dw_b}  Tie {len(results)-ow_b-dw_b}")

    # Correlation
    for sn in ['A-Rewrite', 'B-Translate']:
        deltas = [r['version_scores']['Original']['pct'] - r['version_scores'][sn]['pct'] for r in results]
        rho, pv = stats.spearmanr([r['ppl1'] for r in results], deltas)
        sig = '***' if pv < 0.001 else '**' if pv < 0.01 else '*' if pv < 0.05 else ''
        print(f"    PPL vs damage({sn}): rho={rho:.3f} p={pv:.4f} {sig}")

    # ========================================================
    # Visualization
    # ========================================================
    cjk_font = None
    for fp_path in ['/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/STHeiti Light.ttc']:
        if os.path.exists(fp_path):
            cjk_font = FontProperties(fname=fp_path)
            break

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    colors = ['#e74c3c', '#27ae60', '#3498db']

    # (a) By density group
    ax = axes[0, 0]
    density_order = ['HIGH', 'MID', 'LOW']
    x = np.arange(len(density_order))
    w = 0.25
    for si, (s, c) in enumerate(zip(strategies, colors)):
        vals = []
        for d in density_order:
            g = [r for r in results if r['density'] == d]
            pcts = [r['version_scores'][s]['pct'] for r in g]
            vals.append(np.mean(pcts) if pcts else 0)
        ax.bar(x + (si - 1) * w, vals, w, color=c, alpha=0.85, label=s)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{d}\n(n={sum(1 for r in results if r["density"]==d)})' for d in density_order])
    ax.set_ylabel('Fact Accuracy %')
    ax.set_title('(a) Accuracy by Density Group')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # (b) Scatter: PPL vs delta
    ax = axes[0, 1]
    ppls = [r['ppl1'] for r in results]
    da = [r['version_scores']['Original']['pct'] - r['version_scores']['A-Rewrite']['pct'] for r in results]
    db = [r['version_scores']['Original']['pct'] - r['version_scores']['B-Translate']['pct'] for r in results]
    ax.scatter(ppls, da, s=20, alpha=0.6, color='#27ae60', label='A-Rewrite delta')
    ax.scatter(ppls, db, s=20, alpha=0.6, color='#3498db', label='B-Translate delta', marker='^')
    ax.axhline(y=0, color='k', linewidth=0.5, linestyle='--')
    ax.set_xlabel('Original 1B Perplexity')
    ax.set_ylabel('Accuracy Delta (Orig - Distilled)')
    ax.set_title('(b) Higher PPL → More Distillation Damage?')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (c) Win pie
    ax = axes[1, 0]
    labels_p = [f'Original wins ({ow_b})', f'B-Translate wins ({dw_b})', f'Ties ({len(results)-ow_b-dw_b})']
    sizes_p = [ow_b, dw_b, len(results) - ow_b - dw_b]
    colors_p = ['#e74c3c', '#3498db', '#95a5a6']
    filtered = [(l, s, c) for l, s, c in zip(labels_p, sizes_p, colors_p) if s > 0]
    if filtered:
        ax.pie([f[1] for f in filtered], labels=[f[0] for f in filtered],
               colors=[f[2] for f in filtered], autopct='%1.0f%%', startangle=90, textprops={'fontsize': 10})
    ax.set_title('(c) Original vs B-Translate (Best Strategy)')

    # (d) Per-article top 15
    ax = axes[1, 1]
    top15 = sorted(results, key=lambda r: r['ppl1'], reverse=True)[:15]
    x15 = np.arange(len(top15))
    w15 = 0.25
    for si, (s, c) in enumerate(zip(strategies, colors)):
        vals = [r['version_scores'][s]['pct'] for r in top15]
        ax.bar(x15 + (si - 1) * w15, vals, w15, color=c, alpha=0.85, label=s)
    ax.set_xticks(x15)
    st = [r['title'][:10] for r in top15]
    if cjk_font:
        ax.set_xticklabels(st, fontproperties=cjk_font, fontsize=6, rotation=45, ha='right')
    else:
        ax.set_xticklabels(st, fontsize=6, rotation=45, ha='right')
    ax.set_ylabel('Fact Accuracy %')
    ax.set_title('(d) Top 15 by Perplexity')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        f'Phase 3: Expanded Experiment — {len(results)} Articles\n'
        'Fact-check with 8B judge, stratified sampling, 2 distillation strategies',
        fontsize=13, fontweight='bold')
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    plt.savefig(os.path.join(out_dir, "phase3-expanded-experiment.png"), dpi=150, bbox_inches='tight')
    print(f"\n  ✅ phase3-expanded-experiment.png")

    # Report
    rp = os.path.join(out_dir, "phase3-report.txt")
    with open(rp, 'w') as f:
        f.write(f"Phase 3: {len(results)} Articles\n{'=' * 70}\n\n")
        for s in strategies:
            pcts = [r['version_scores'][s]['pct'] for r in results]
            f.write(f"  {s:14s}: {np.mean(pcts):.1f}% (std={np.std(pcts):.1f})\n")
        f.write(f"\nBy density:\n")
        for d in ['HIGH', 'MID', 'LOW']:
            g = [r for r in results if r['density'] == d]
            if g:
                f.write(f"  [{d}] n={len(g)} avg_ppl1={np.mean([r['ppl1'] for r in g]):.0f}\n")
                for s in strategies:
                    pcts = [r['version_scores'][s]['pct'] for r in g]
                    f.write(f"    {s}: {np.mean(pcts):.1f}%\n")
        f.write(f"\nHead-to-head:\n  vs A: Orig={ow_a} Dist={dw_a}\n  vs B: Orig={ow_b} Dist={dw_b}\n")
        f.write(f"\nPer-article:\n")
        f.write(f"{'Title':25s} {'Dens':5s} {'PPL':>5s} {'Orig':>5s} {'A':>5s} {'B':>5s}\n")
        for r in sorted(results, key=lambda x: x['ppl1'], reverse=True):
            f.write(f"{r['title'][:25]:25s} {r['density']:5s} {r['ppl1']:5.0f} "
                    f"{r['version_scores']['Original']['pct']:5.0f} "
                    f"{r['version_scores']['A-Rewrite']['pct']:5.0f} "
                    f"{r['version_scores']['B-Translate']['pct']:5.0f}\n")
    print(f"  ✅ phase3-report.txt")


if __name__ == "__main__":
    main()
