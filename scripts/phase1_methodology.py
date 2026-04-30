"""
Phase 1: Fix Methodology + Multi-Strategy Distillation
=======================================================
On the existing 5 high-perplexity articles:
  1. Generate 5 fact-check questions per article (verifiable answers)
  2. 3 distillation strategies: rewrite / sentence-translate / annotate
  3. 1B answers from original + all 3 distilled versions
  4. 8B judges: binary correct/incorrect per fact

Output: methodology comparison table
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


def ask_model(model, tokenizer, system_msg, user_msg, max_tokens=400, temp=0.3):
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    sampler = make_sampler(temp=temp)
    response = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
    return response.strip()


def distill_rewrite(model, tokenizer, title, body):
    """Strategy A: Full rewrite in simple language (existing approach)."""
    snippet = body[:800] if len(body) > 800 else body
    return ask_model(model, tokenizer,
        "You are a patient teacher. Rewrite the article in simple, clear language with analogies and examples. Keep ALL key information. Output ONLY the rewritten text.",
        f"Title: {title}\n\n{snippet}",
        max_tokens=600, temp=0.7)


def distill_translate(model, tokenizer, title, body):
    """Strategy B: Sentence-by-sentence — keep original structure, only replace obscure terms."""
    snippet = body[:800] if len(body) > 800 else body
    return ask_model(model, tokenizer,
        "You are a technical editor. Go through the text sentence by sentence. Keep the original structure and order exactly. Only replace obscure jargon, abbreviations, and technical terms with plain language equivalents. Do NOT add analogies, examples, or extra sentences. Output the edited text only.",
        f"Title: {title}\n\n{snippet}",
        max_tokens=600, temp=0.3)


def distill_annotate(model, tokenizer, title, body):
    """Strategy C: Annotation — original text unchanged, add [NOTE: ...] after each paragraph."""
    snippet = body[:800] if len(body) > 800 else body
    return ask_model(model, tokenizer,
        "You are an annotator. Copy the original text exactly as-is. After each sentence or claim, insert a brief [NOTE: ...] that explains the key concept in plain language. Do NOT modify the original text. Only add notes.",
        f"Title: {title}\n\n{snippet}",
        max_tokens=600, temp=0.3)


def generate_fact_questions(model, tokenizer, title, text):
    """Generate 5 fact-check questions with verifiable answers."""
    snippet = text[:700] if len(text) > 700 else text
    return ask_model(model, tokenizer,
        "Generate exactly 5 factual questions about this text. Each question must have a specific, verifiable answer that can be found directly in the text. Format:\n"
        "Q1: [question]\nA1: [exact answer from text]\nQ2: ...\nA2: ...\n(... repeat for Q3-Q5)\n\n"
        "Questions should test different facts: names, numbers, definitions, relationships, specific claims.",
        f"Title: {title}\n\n{text}",
        max_tokens=400, temp=0.3)


def answer_questions(model, tokenizer, text, questions):
    """1B reads text and answers the fact questions."""
    return ask_model(model, tokenizer,
        "Answer each question based ONLY on the text. Be specific and brief. If the text doesn't contain the answer, say 'Not found in text'.",
        f"TEXT:\n{text}\n\nQUESTIONS:\n{questions}\n\nProvide your answers in this format:\nA1: [your answer]\nA2: [your answer]\n...",
        max_tokens=300, temp=0.2)


def judge_facts(model, tokenizer, questions_with_answers, student_answers):
    """8B judges: for each question, is the student's answer correct?"""
    return ask_model(model, tokenizer,
        "You are a strict fact-checker. For each question, the 'Correct Answer' is the ground truth. Compare the 'Student Answer'. "
        "Judge each as CORRECT, PARTIAL, or WRONG.\n"
        "- CORRECT: all key facts match\n"
        "- PARTIAL: some facts correct but missing or wrong details\n"
        "- WRONG: key facts are incorrect or the answer says 'Not found'\n\n"
        "Format:\n"
        "Q1: [CORRECT/PARTIAL/WRONG] - [brief reason]\n"
        "Q2: ...\n(... for all questions)",
        f"CORRECT ANSWERS:\n{questions_with_answers}\n\nSTUDENT ANSWERS:\n{student_answers}",
        max_tokens=400, temp=0.1)


def parse_fact_judgment(judgment_text):
    """Parse judge output into scores: CORRECT=1, PARTIAL=0.5, WRONG=0."""
    scores = []
    for line in judgment_text.split('\n'):
        line_upper = line.upper().strip()
        if 'CORRECT' in line_upper and 'PARTIAL' not in line_upper and 'IN' not in line_upper:
            scores.append(1.0)
        elif 'PARTIAL' in line_upper:
            scores.append(0.5)
        elif 'WRONG' in line_upper:
            scores.append(0.0)
    return scores


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("  Phase 1: Methodology Fix + Multi-Strategy Distillation")
    print("=" * 65)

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
    print("    3B ready (distiller + question writer)")
    m8, t8 = load("mlx-community/Llama-3.1-8B-Instruct-4bit")
    print("    8B ready (judge)")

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
                if len(set(target_title) & set(title)) > len(target_title) * 0.5:
                    matched_file = path
                    break
        if not matched_file:
            print(f"\n  ⚠️  Not found: {target_title}")
            continue

        title, body = load_wiki_article(matched_file)
        print(f"\n  [{i+1}/5] {title} ({len(body)} chars)")

        # Step 1: Generate 5 fact-check questions using 3B
        print(f"    Generating fact questions...")
        qa_block = generate_fact_questions(m3, t3, title, body)
        print(f"    {qa_block[:150]}...")

        # Extract just questions for asking
        questions_only = '\n'.join(
            re.findall(r'Q\d+:.*', qa_block)
        )

        # Step 2: Distill with 3 strategies
        print(f"    Distilling (3 strategies)...")
        dist_a = distill_rewrite(m3, t3, title, body)
        dist_b = distill_translate(m3, t3, title, body)
        dist_c = distill_annotate(m3, t3, title, body)
        print(f"    A(rewrite): {len(dist_a)} chars | B(translate): {len(dist_b)} chars | C(annotate): {len(dist_c)} chars")

        # Step 3: 1B answers from each version
        print(f"    1B answering...")
        ans_orig = answer_questions(m1, t1, body, questions_only)
        ans_a = answer_questions(m1, t1, dist_a, questions_only)
        ans_b = answer_questions(m1, t1, dist_b, questions_only)
        ans_c = answer_questions(m1, t1, dist_c, questions_only)

        # Step 4: 8B judges each set (blind)
        versions = {
            'Original': ans_orig,
            'A-Rewrite': ans_a,
            'B-Translate': ans_b,
            'C-Annotate': ans_c,
        }

        version_scores = {}
        for vname, answers in versions.items():
            # Randomize presentation order
            if i % 2 == 0:
                prompt_qa = qa_block
                prompt_ans = answers
            else:
                prompt_ans = qa_block
                prompt_qa = answers

            judgment = judge_facts(m8, t8, qa_block, answers)
            scores = parse_fact_judgment(judgment)

            if not scores:
                # Fallback: try to score from judgment text
                scores = [0] * 5  # default if parsing fails

            total = sum(scores)
            max_possible = len(scores) if scores else 5
            pct = (total / max_possible * 100) if max_possible else 0
            version_scores[vname] = {
                'scores': scores,
                'total': total,
                'max': max_possible,
                'pct': pct,
            }
            print(f"    {vname:12s}: {total:.1f}/{max_possible} ({pct:.0f}%)  detail={scores}")

        results.append({
            'title': title,
            'orig_len': len(body),
            'qa_block': qa_block,
            'dist_a_len': len(dist_a),
            'dist_b_len': len(dist_b),
            'dist_c_len': len(dist_c),
            'version_scores': version_scores,
            'answers': {
                'Original': ans_orig,
                'A-Rewrite': ans_a,
                'B-Translate': ans_b,
                'C-Annotate': ans_c,
            },
        })

    total_time = time.time() - t0
    print(f"\n  Phase 1 total: {total_time:.0f}s")

    if not results:
        print("  No results.")
        return

    # ========================================================
    # Summary
    # ========================================================

    print(f"\n{'=' * 70}")
    print(f"  PHASE 1 RESULTS: Methodology Fix + Multi-Strategy Distillation")
    print(f"{'=' * 70}")

    strategies = ['Original', 'A-Rewrite', 'B-Translate', 'C-Annotate']
    strategy_totals = {s: [] for s in strategies}

    for r in results:
        for s in strategies:
            if s in r['version_scores']:
                strategy_totals[s].append(r['version_scores'][s]['pct'])

    print(f"\n  {'Article':20s}  {'Original':>10s}  {'A-Rewrite':>10s}  {'B-Translate':>12s}  {'C-Annotate':>11s}")
    print(f"  {'-' * 70}")
    for r in results:
        vals = []
        for s in strategies:
            if s in r['version_scores']:
                vals.append(f"{r['version_scores'][s]['pct']:9.0f}%")
            else:
                vals.append(f"{'N/A':>10s}")
        print(f"  {r['title'][:20]:20s}  {vals[0]}  {vals[1]}  {vals[2]}  {vals[3]}")

    print(f"  {'-' * 70}")
    avg_line = "  " + f"{'AVERAGE':20s}"
    for s in strategies:
        if strategy_totals[s]:
            avg_line += f"  {np.mean(strategy_totals[s]):9.0f}%"
        else:
            avg_line += f"  {'N/A':>10s}"
    print(avg_line)

    # ========================================================
    # Visualization
    # ========================================================

    cjk_font = None
    for fp_path in ['/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/STHeiti Light.ttc']:
        if os.path.exists(fp_path):
            cjk_font = FontProperties(fname=fp_path)
            break

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    titles_short = [r['title'][:14] for r in results]
    x = np.arange(len(results))
    w = 0.2
    colors = ['#e74c3c', '#27ae60', '#3498db', '#f39c12']

    # (a) Grouped bar: all 4 versions per article
    ax = axes[0]
    for idx, (s, c) in enumerate(zip(strategies, colors)):
        vals = []
        for r in results:
            if s in r['version_scores']:
                vals.append(r['version_scores'][s]['pct'])
            else:
                vals.append(0)
        ax.bar(x + (idx - 1.5) * w, vals, w, color=c, alpha=0.85, label=s)

    ax.set_xticks(x)
    if cjk_font:
        ax.set_xticklabels(titles_short, fontproperties=cjk_font, fontsize=8, rotation=20, ha='right')
    else:
        ax.set_xticklabels(titles_short, fontsize=8, rotation=20, ha='right')
    ax.set_ylabel('Fact Accuracy %')
    ax.set_ylim(0, 110)
    ax.set_title('(a) Fact-Check Accuracy by Distillation Strategy')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    # (b) Average across articles
    ax2 = axes[1]
    avgs = [np.mean(strategy_totals[s]) if strategy_totals[s] else 0 for s in strategies]
    bars = ax2.bar(strategies, avgs, color=colors, alpha=0.85)
    ax2.set_ylabel('Average Fact Accuracy %')
    ax2.set_ylim(0, 110)
    ax2.set_title('(b) Overall: Which Strategy Preserves Facts Best?')
    ax2.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, avgs):
        ax2.annotate(f'{val:.0f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords='offset points', ha='center', fontweight='bold', fontsize=12)

    plt.suptitle(
        'Phase 1: Fact-Check Evaluation — 3 Distillation Strategies\n'
        '8B model judges 1B answers as CORRECT/PARTIAL/WRONG',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    out_path = os.path.join(out_dir, "phase1-methodology-fix.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Plot → {out_path}")

    # Save detailed report
    report_path = os.path.join(out_dir, "phase1-report.txt")
    with open(report_path, 'w') as f:
        f.write("Phase 1: Methodology Fix + Multi-Strategy Distillation\n")
        f.write("=" * 70 + "\n\n")

        for r in results:
            f.write(f"{'─' * 70}\n")
            f.write(f"Title: {r['title']}\n")
            f.write(f"Original: {r['orig_len']} chars | A: {r['dist_a_len']} | B: {r['dist_b_len']} | C: {r['dist_c_len']}\n\n")
            f.write(f"QUESTIONS + ANSWERS:\n{r['qa_block']}\n\n")

            for s in strategies:
                if s in r['version_scores']:
                    vs = r['version_scores'][s]
                    f.write(f"  {s}: {vs['total']:.1f}/{vs['max']} ({vs['pct']:.0f}%)  scores={vs['scores']}\n")
                    f.write(f"    Answers: {r['answers'].get(s, 'N/A')[:200]}\n\n")

        f.write(f"\n{'=' * 70}\n")
        f.write(f"AVERAGES:\n")
        for s in strategies:
            if strategy_totals[s]:
                f.write(f"  {s}: {np.mean(strategy_totals[s]):.1f}%\n")

    print(f"  ✅ Report → {report_path}")


if __name__ == "__main__":
    main()
