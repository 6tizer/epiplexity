"""
Phase 1: Fixed Methodology + Multi-Strategy Distillation
=========================================================
5 articles × 3 distillation strategies × 5 fact-check questions × 8B judge

Strategies:
  A. Plain rewrite (existing approach — add analogies, explain)
  B. Sentence-by-sentence translation (keep structure, simplify vocab)
  C. Annotated version (original untouched + annotations after each paragraph)

Evaluation:
  - 5 fact-check questions with verifiable answers from original text
  - 8B model as blind judge (binary correct/incorrect scoring)
  - Compare: original vs A vs B vs C
"""

import os, re, time, json, gzip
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
    return float(np.exp(-np.mean(log_probs)))


def ask_model(model, tokenizer, system_msg, user_msg, max_tokens=300, temp=0.3):
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    sampler = make_sampler(temp=temp)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False).strip()


# ============================================================
# Three Distillation Strategies
# ============================================================

def distill_A_plain(model, tokenizer, title, body):
    """Strategy A: Plain rewrite — add analogies, explanations"""
    snippet = body[:800]
    return ask_model(model, tokenizer,
        "You are a patient teacher. Rewrite this text in simple, clear language. Add analogies and examples to explain each concept. Keep ALL key facts. Output ONLY the rewritten text.",
        f"Title: {title}\n\n{snippet}", max_tokens=600, temp=0.7)


def distill_B_sentence(model, tokenizer, title, body):
    """Strategy B: Sentence-by-sentence — keep structure, simplify vocab only"""
    snippet = body[:800]
    return ask_model(model, tokenizer,
        "Rewrite this text sentence by sentence. Keep the EXACT same structure and order. For each sentence, only replace uncommon words with common ones. Do NOT add any new sentences, analogies, or explanations. Output ONLY the rewritten text.",
        f"Title: {title}\n\n{snippet}", max_tokens=600, temp=0.3)


def distill_C_annotate(model, tokenizer, title, body):
    """Strategy C: Annotated — original text with [NOTE: ...] annotations"""
    snippet = body[:800]
    return ask_model(model, tokenizer,
        "Take this text and keep it COMPLETELY UNCHANGED. After each paragraph or logical section, add a [NOTE: ...] annotation that explains any difficult concepts in simple terms. Do not modify the original text at all. Output the original text with annotations added.",
        f"Title: {title}\n\n{snippet}", max_tokens=800, temp=0.3)


# ============================================================
# Fact-Check Questions + Scoring
# ============================================================

def generate_fact_questions(model, tokenizer, title, body):
    """Generate 5 fact-check questions with verifiable answers."""
    snippet = body[:600]
    return ask_model(model, tokenizer,
        "Generate exactly 5 factual questions about this text. Each question must have a specific, verifiable answer that can be found directly in the text (not from general knowledge). "
        "For each question, also provide the correct answer on the same line.\n"
        "Format each line exactly like:\n"
        "Q1: [question]? || A1: [answer]\n"
        "Q2: [question]? || A2: [answer]\n"
        "etc.",
        f"Title: {title}\n\n{snippet}", max_tokens=400, temp=0.3)


def parse_qa_pairs(text):
    """Parse Q/A pairs from the generated text."""
    pairs = []
    for line in text.split('\n'):
        line = line.strip()
        if '||' in line and ('Q' in line[:5]):
            parts = line.split('||')
            if len(parts) == 2:
                q = parts[0].strip()
                a = parts[1].strip()
                # Clean up prefixes
                q = re.sub(r'^Q\d+\s*:\s*', '', q)
                a = re.sub(r'^A\d+\s*:\s*', '', a)
                if q and a:
                    pairs.append((q, a))
    return pairs


def answer_questions(model, tokenizer, text, qa_pairs):
    """Model reads text and answers the questions."""
    questions_text = '\n'.join([f"Q{i+1}: {q}" for i, (q, _) in enumerate(qa_pairs)])
    return ask_model(model, tokenizer,
        "Answer each question based ONLY on the provided text. Be specific and concise. Format each answer on its own line:\nA1: [your answer]\nA2: [your answer]\netc.",
        f"TEXT:\n{text}\n\nQUESTIONS:\n{questions_text}", max_tokens=300, temp=0.3)


def score_answers(judge_model, judge_tokenizer, qa_pairs, given_answers):
    """8B judge scores each answer as correct/partial/incorrect."""
    scoring_prompt = ""
    for i, (q, correct_a) in enumerate(qa_pairs):
        given = "N/A"
        # Try to extract answer for this question number
        for line in given_answers.split('\n'):
            line = line.strip()
            match = re.match(rf'^A{i+1}\s*:\s*(.+)', line, re.IGNORECASE)
            if match:
                given = match.group(1).strip()
                break
        scoring_prompt += f"Question {i+1}: {q}\nCorrect answer: {correct_a}\nGiven answer: {given}\n\n"

    result = ask_model(judge_model, judge_tokenizer,
        "You are a precise fact-checker. For each question below, compare the 'Given answer' against the 'Correct answer'. "
        "Score each as:\n"
        "  2 = CORRECT (all key facts match)\n"
        "  1 = PARTIAL (some facts correct, some missing or wrong)\n"
        "  0 = INCORRECT (key facts are wrong or missing)\n\n"
        "Output ONLY scores in this exact format:\n"
        "S1: 2\nS2: 1\nS3: 0\netc. One per line. No explanation.",
        scoring_prompt, max_tokens=100, temp=0.1)

    # Parse scores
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
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Phase 1: Fixed Methodology + Multi-Strategy Distillation")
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
                clean = re.sub(r'^\d+\s+', '', line)
                clean = re.sub(r'\s+\d+\.\d+.*$', '', clean)
                clean = clean.strip()
                if clean:
                    top_titles.append(clean)

    print(f"\n  Articles: {top_titles}")

    # Load models
    print("\n  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("    1B ready (reader)")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("    3B ready (question writer + distiller)")
    m8, t8 = load("mlx-community/Llama-3.1-8B-Instruct-4bit")
    print("    8B ready (judge)")

    all_files = [f for f in os.listdir(wiki_dir) if f.endswith('.md')]

    results = []
    t0 = time.time()

    for idx, target_title in enumerate(top_titles):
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
        print(f"\n  [{idx+1}/5] {title} ({len(body)} chars)")

        # === Generate fact-check questions ===
        print(f"    Generating fact questions (3B)...")
        qa_raw = generate_fact_questions(m3, t3, title, body)
        qa_pairs = parse_qa_pairs(qa_raw)
        if len(qa_pairs) < 3:
            print(f"    ⚠️ Only got {len(qa_pairs)} QA pairs, skipping")
            continue
        print(f"    Got {len(qa_pairs)} QA pairs")

        for q, a in qa_pairs:
            print(f"      Q: {q[:60]}... → A: {a[:60]}...")

        # === Distill with 3 strategies ===
        print(f"    Strategy A: Plain rewrite...")
        distilled_A = distill_A_plain(m3, t3, title, body)
        print(f"      → {len(distilled_A)} chars")

        print(f"    Strategy B: Sentence-by-sentence...")
        distilled_B = distill_B_sentence(m3, t3, title, body)
        print(f"      → {len(distilled_B)} chars")

        print(f"    Strategy C: Annotated...")
        distilled_C = distill_C_annotate(m3, t3, title, body)
        print(f"      → {len(distilled_C)} chars")

        # === Perplexity on all versions ===
        versions = {
            'original': body,
            'distill_A': distilled_A,
            'distill_B': distilled_B,
            'distill_C': distilled_C,
        }

        ppl_results = {}
        for vname, vtext in versions.items():
            ppl1 = compute_perplexity(m1, t1, vtext)
            ppl3 = compute_perplexity(m3, t3, vtext)
            ppl_results[vname] = {'ppl1': ppl1, 'ppl3': ppl3}

        print(f"    Perplexity:")
        for vname, p in ppl_results.items():
            print(f"      {vname:12s}  1B={p['ppl1']:6.1f}  3B={p['ppl3']:6.1f}")

        # === Answer questions from each version ===
        print(f"    Answering from each version (1B)...")
        answer_scores = {}

        for vname, vtext in versions.items():
            answers = answer_questions(m1, t1, vtext, qa_pairs)
            scores = score_answers(m8, t8, qa_pairs, answers)
            total = sum(scores)
            max_possible = len(qa_pairs) * 2
            answer_scores[vname] = {
                'scores': scores,
                'total': total,
                'max': max_possible,
                'pct': total / max_possible * 100 if max_possible else 0,
            }
            print(f"      {vname:12s}  scores={scores}  total={total}/{max_possible} ({total/max_possible*100:.0f}%)")

        results.append({
            'title': title,
            'orig_len': len(body),
            'qa_pairs': qa_pairs,
            'versions': {k: len(v) for k, v in versions.items()},
            'ppl': ppl_results,
            'scores': answer_scores,
        })

    total_time = time.time() - t0
    print(f"\n  Total Phase 1 time: {total_time:.0f}s")

    if not results:
        print("  No results!")
        return

    # ========================================================
    # Summary
    # ========================================================
    print(f"\n{'=' * 70}")
    print(f"  PHASE 1 SUMMARY")
    print(f"{'=' * 70}")

    # Aggregate scores
    version_totals = {v: 0 for v in ['original', 'distill_A', 'distill_B', 'distill_C']}
    version_maxes = {v: 0 for v in ['original', 'distill_A', 'distill_B', 'distill_C']}

    for r in results:
        print(f"\n  {r['title']}")
        for vname in ['original', 'distill_A', 'distill_B', 'distill_C']:
            s = r['scores'][vname]
            p = r['ppl'][vname]
            print(f"    {vname:12s}  1B-PPL={p['ppl1']:6.1f}  QA={s['total']}/{s['max']} ({s['pct']:.0f}%)")
            version_totals[vname] += s['total']
            version_maxes[vname] += s['max']

    print(f"\n  AGGREGATE:")
    for vname in ['original', 'distill_A', 'distill_B', 'distill_C']:
        pct = version_totals[vname] / version_maxes[vname] * 100
        print(f"    {vname:12s}  {version_totals[vname]}/{version_maxes[vname]}  ({pct:.1f}%)")

    # ========================================================
    # Visualization
    # ========================================================
    cjk_font = None
    for fp_path in ['/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/STHeiti Light.ttc']:
        if os.path.exists(fp_path):
            cjk_font = FontProperties(fname=fp_path)
            break

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    titles_short = [r['title'][:14] for r in results]
    x = np.arange(len(results))
    w = 0.2
    version_labels = {'original': 'Original', 'distill_A': 'A: Plain rewrite',
                      'distill_B': 'B: Sentence', 'distill_C': 'C: Annotated'}
    colors = {'original': '#e74c3c', 'distill_A': '#27ae60', 'distill_B': '#3498db', 'distill_C': '#f39c12'}

    # (a) QA scores per article
    ax = axes[0]
    for vi, (vname, label) in enumerate(version_labels.items()):
        vals = [r['scores'][vname]['pct'] for r in results]
        ax.bar(x + (vi - 1.5) * w, vals, w, color=colors[vname], alpha=0.85, label=label)

    ax.set_xticks(x)
    if cjk_font:
        ax.set_xticklabels(titles_short, fontproperties=cjk_font, fontsize=8, rotation=20, ha='right')
    else:
        ax.set_xticklabels(titles_short, fontsize=8, rotation=20, ha='right')
    ax.set_ylabel('QA Score (%)')
    ax.set_ylim(0, 110)
    ax.set_title('(a) Fact-Check QA Score by Strategy')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    # (b) Aggregate comparison
    ax2 = axes[1]
    agg_names = [version_labels[v] for v in ['original', 'distill_A', 'distill_B', 'distill_C']]
    agg_pcts = [version_totals[v] / version_maxes[v] * 100 for v in ['original', 'distill_A', 'distill_B', 'distill_C']]
    agg_colors = [colors[v] for v in ['original', 'distill_A', 'distill_B', 'distill_C']]

    bars = ax2.bar(agg_names, agg_pcts, color=agg_colors, alpha=0.85)
    for bar, pct in zip(bars, agg_pcts):
        ax2.annotate(f'{pct:.0f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height() + 1),
                     ha='center', fontsize=11, fontweight='bold')
    ax2.set_ylabel('QA Score (%)')
    ax2.set_ylim(0, 110)
    ax2.set_title('(b) Aggregate QA Score')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        'Phase 1: Multi-Strategy Distillation + Fact-Check QA\n'
        '3 distillation strategies × 5 articles × 8B blind judge',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    out_path = os.path.join(out_dir, "phase1-multistrategy-results.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Plot → {out_path}")

    # Save detailed report
    report_path = os.path.join(out_dir, "phase1-multistrategy-report.txt")
    with open(report_path, 'w') as f:
        f.write("Phase 1: Multi-Strategy Distillation + Fact-Check QA\n")
        f.write("=" * 70 + "\n\n")

        for vname in ['original', 'distill_A', 'distill_B', 'distill_C']:
            pct = version_totals[vname] / version_maxes[vname] * 100
            f.write(f"  {version_labels[vname]:25s}  {version_totals[vname]}/{version_maxes[vname]}  ({pct:.1f}%)\n")

        f.write(f"\n{'─' * 70}\n\n")

        for r in results:
            f.write(f"Title: {r['title']}\n")
            f.write(f"Original length: {r['orig_len']} chars\n\n")

            for qi, (q, a) in enumerate(r['qa_pairs']):
                f.write(f"  Q{qi+1}: {q}\n  A: {a}\n\n")

            for vname in ['original', 'distill_A', 'distill_B', 'distill_C']:
                s = r['scores'][vname]
                p = r['ppl'][vname]
                f.write(f"  {version_labels[vname]:25s}  PPL={p['ppl1']:6.1f}  QA={s['scores']}  {s['total']}/{s['max']}\n")
            f.write(f"\n{'─' * 70}\n\n")

    print(f"  ✅ Report → {report_path}")


if __name__ == "__main__":
    main()
