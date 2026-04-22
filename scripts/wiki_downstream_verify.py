"""
Downstream Task Verification
==============================
Does distilled knowledge actually transfer better?

Pipeline:
  1. Load 5 original + 5 distilled articles
  2. For each article, generate 2 questions (answerable only from content)
  3. 1B model reads original → answers questions
  4. 1B model reads distilled → answers same questions
  5. 3B model judges both answers blind (doesn't know which is which)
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


def ask_model(model, tokenizer, system_msg, user_msg, max_tokens=300, temp=0.3):
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    sampler = make_sampler(temp=temp)
    response = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
    return response.strip()


def distill_article(model, tokenizer, title, body):
    snippet = body[:800] if len(body) > 800 else body
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a patient teacher. Rewrite complex technical content in simple, clear language with analogies and examples. Keep ALL key information. Output ONLY the rewritten text.<|eot_id|><|start_header_id|>user<|end_header_id|>
Rewrite in simple language:

Title: {title}

{snippet}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    sampler = make_sampler(temp=0.7)
    response = generate(model, tokenizer, prompt=prompt, max_tokens=600, sampler=sampler, verbose=False)
    return response.strip()


def generate_questions(model, tokenizer, title, text):
    """3B generates 2 questions that can ONLY be answered from this text."""
    snippet = text[:600] if len(text) > 600 else text
    response = ask_model(model, tokenizer,
        "You are an exam writer. Generate exactly 2 questions about the text below. The questions must be answerable ONLY by reading the text, not from general knowledge. Each question should test a specific technical claim or detail from the text. Format: one question per line, numbered 1. and 2.",
        f"Title: {title}\n\n{text}",
        max_tokens=200, temp=0.5)
    return response


def answer_from_text(model, tokenizer, text, questions):
    """Model reads text, then answers questions."""
    response = ask_model(model, tokenizer,
        "Answer the questions based ONLY on the provided text. Be specific and concise. If the text doesn't contain enough information, say so.",
        f"TEXT:\n{text}\n\nQUESTIONS:\n{questions}\n\nANSWERS:",
        max_tokens=300, temp=0.3)
    return response


def judge_answers(model, tokenizer, questions, answer_a, answer_b):
    """3B judges two answers blind. Scores each 1-5."""
    response = ask_model(model, tokenizer,
        "You are an expert grader. You will see questions and two different sets of answers (Answer A and Answer B). Score each answer 1-5 on: accuracy, completeness, specificity. Then declare a winner.\n\n"
        "Format exactly like this:\n"
        "Answer A score: [1-5]\n"
        "Answer B score: [1-5]\n"
        "Winner: [A/B/Tie]\n"
        "Reason: [one sentence]",
        f"QUESTIONS:\n{questions}\n\nANSWER A:\n{answer_a}\n\nANSWER B:\n{answer_b}",
        max_tokens=300, temp=0.2)
    return response


def parse_judge(text):
    """Extract scores and winner from judge output (handles varied formats)."""
    score_a, score_b, winner = None, None, "Unknown"

    # Try to find all numbers associated with Answer A and Answer B
    # Look for patterns like "Answer A score: 4" or "Answer A score:\n1. Accuracy: 3\n2. ..."
    lines = text.split('\n')

    # Extract winner first (most reliable)
    for line in lines:
        line_lower = line.lower().strip()
        if line_lower.startswith('winner'):
            if re.search(r'winner[:\s]*a\b', line_lower):
                winner = 'A'
            elif re.search(r'winner[:\s]*b\b', line_lower):
                winner = 'B'
            elif 'tie' in line_lower:
                winner = 'Tie'

    # Strategy 1: Look for "Answer X score: N" on a single line
    for line in lines:
        line_lower = line.lower().strip()
        if 'answer a score' in line_lower:
            nums = re.findall(r'(\d+)', line)
            if nums:
                score_a = int(nums[-1])
        elif 'answer b score' in line_lower:
            nums = re.findall(r'(\d+)', line)
            if nums:
                score_b = int(nums[-1])

    # Strategy 2: If single-line not found, sum per-question scores
    if score_a is None:
        a_scores = []
        b_scores = []
        in_a_section = False
        in_b_section = False
        for line in lines:
            line_lower = line.lower().strip()
            if 'answer a' in line_lower and 'score' in line_lower:
                in_a_section = True
                in_b_section = False
                continue
            elif 'answer b' in line_lower and 'score' in line_lower:
                in_b_section = True
                in_a_section = False
                continue
            elif line_lower.startswith('winner'):
                in_a_section = False
                in_b_section = False
                continue

            # Extract individual metric scores like "Accuracy: 3"
            nums = re.findall(r':\s*(\d+)\s*$', line.strip())
            if nums:
                val = int(nums[0])
                if in_a_section and val <= 5:
                    a_scores.append(val)
                elif in_b_section and val <= 5:
                    b_scores.append(val)

        if a_scores:
            score_a = round(np.mean(a_scores), 1)
        if b_scores:
            score_b = round(np.mean(b_scores), 1)

    return score_a, score_b, winner


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Downstream Task Verification")
    print("  Does distilled knowledge transfer better?")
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

    print(f"\n  Articles:")
    for i, t in enumerate(top_titles):
        print(f"    {i+1}. {t}")

    # Load models
    print("\n  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("    1B ready (reader + answerer)")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("    3B ready (question writer + judge)")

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

        # Step 1: Distill
        print(f"    Step 1: Distilling...")
        distilled = distill_article(m3, t3, title, body)
        print(f"    Distilled: {len(body)} → {len(distilled)} chars")

        # Step 2: Generate questions from original (using 3B)
        print(f"    Step 2: Generating questions...")
        questions = generate_questions(m3, t3, title, body)
        print(f"    Questions:\n{questions}")

        # Step 3: 1B reads original → answers
        print(f"    Step 3: 1B answers from ORIGINAL...")
        answers_orig = answer_from_text(m1, t1, body, questions)
        print(f"    Original answers: {answers_orig[:120]}...")

        # Step 4: 1B reads distilled → answers
        print(f"    Step 4: 1B answers from DISTILLED...")
        answers_dist = answer_from_text(m1, t1, distilled, questions)
        print(f"    Distilled answers: {answers_dist[:120]}...")

        # Step 5: 3B judges blind (randomize A/B to avoid position bias)
        # Even rounds: A=orig, B=distilled; Odd rounds: A=distilled, B=orig
        if i % 2 == 0:
            a_text, b_text = answers_orig, answers_dist
            a_label, b_label = "Original", "Distilled"
        else:
            a_text, b_text = answers_dist, answers_orig
            a_label, b_label = "Distilled", "Original"

        print(f"    Step 5: 3B judging (blind)...")
        judgment = judge_answers(m3, t3, questions, a_text, b_text)
        score_a, score_b, winner_raw = parse_judge(judgment)

        # Map back to original/distilled
        if winner_raw == 'A':
            winner = a_label
        elif winner_raw == 'B':
            winner = b_label
        else:
            winner = 'Tie'

        if score_a is not None and score_b is not None:
            orig_score = score_a if a_label == "Original" else score_b
            dist_score = score_b if a_label == "Original" else score_a
        else:
            orig_score, dist_score = None, None

        print(f"    Judgment: {judgment[:200]}")
        print(f"    → Original score: {orig_score}, Distilled score: {dist_score}, Winner: {winner}")

        results.append({
            'title': title,
            'questions': questions,
            'answers_orig': answers_orig,
            'answers_dist': answers_dist,
            'judgment': judgment,
            'orig_score': orig_score,
            'dist_score': dist_score,
            'winner': winner,
            'orig_len': len(body),
            'distill_len': len(distilled),
        })

    total_time = time.time() - t0
    print(f"\n  Total: {total_time:.0f}s")

    if not results:
        print("  No results.")
        return

    # ========================================================
    # Results summary
    # ========================================================

    print(f"\n{'=' * 70}")
    print(f"  DOWNSTREAM TASK RESULTS")
    print(f"{'=' * 70}")

    valid = [r for r in results if r['orig_score'] is not None and r['dist_score'] is not None]

    if valid:
        avg_orig = np.mean([r['orig_score'] for r in valid])
        avg_dist = np.mean([r['dist_score'] for r in valid])
        orig_wins = sum(1 for r in valid if r['winner'] == 'Original')
        dist_wins = sum(1 for r in valid if r['winner'] == 'Distilled')
        ties = sum(1 for r in valid if r['winner'] == 'Tie')

        print(f"\n  Average scores:")
        print(f"    Original:  {avg_orig:.1f} / 5")
        print(f"    Distilled: {avg_dist:.1f} / 5")
        print(f"\n  Win count:")
        print(f"    Original wins: {orig_wins}")
        print(f"    Distilled wins: {dist_wins}")
        print(f"    Ties: {ties}")

        print(f"\n  Per-article breakdown:")
        print(f"  {'Title':20s}  {'Orig':>5s}  {'Dist':>5s}  {'Winner':10s}")
        print(f"  {'-' * 50}")
        for r in results:
            o = r['orig_score'] if r['orig_score'] else '?'
            d = r['dist_score'] if r['dist_score'] else '?'
            print(f"  {r['title'][:20]:20s}  {str(o):>5s}  {str(d):>5s}  {r['winner']:10s}")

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

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    titles_short = [r['title'][:14] for r in results]
    x = np.arange(len(results))

    # (a) Score comparison
    ax = axes[0]
    w = 0.35
    orig_scores = [r['orig_score'] if r['orig_score'] else 0 for r in results]
    dist_scores = [r['dist_score'] if r['dist_score'] else 0 for r in results]

    bars1 = ax.bar(x - w/2, orig_scores, w, color='#e74c3c', alpha=0.85, label='Original')
    bars2 = ax.bar(x + w/2, dist_scores, w, color='#27ae60', alpha=0.85, label='Distilled')
    ax.set_xticks(x)
    if cjk_font:
        ax.set_xticklabels(titles_short, fontproperties=cjk_font, fontsize=8, rotation=20, ha='right')
    else:
        ax.set_xticklabels(titles_short, fontsize=8, rotation=20, ha='right')
    ax.set_ylabel('Score (1-5)')
    ax.set_ylim(0, 5.5)
    ax.set_title('(a) Answer Quality: 1B Reading Original vs Distilled')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Annotate winner
    for idx, r in enumerate(results):
        if r['winner'] == 'Distilled' and r['dist_score'] is not None:
            ax.annotate('✓', xy=(idx + w/2, r['dist_score'] + 0.15), fontsize=12, ha='center', color='#27ae60', fontweight='bold')
        elif r['winner'] == 'Original' and r['orig_score'] is not None:
            ax.annotate('✓', xy=(idx - w/2, r['orig_score'] + 0.15), fontsize=12, ha='center', color='#e74c3c', fontweight='bold')

    # (b) Win summary pie
    ax2 = axes[1]
    labels = []
    sizes = []
    colors = []
    if orig_wins > 0:
        labels.append(f'Original wins ({orig_wins})')
        sizes.append(orig_wins)
        colors.append('#e74c3c')
    if dist_wins > 0:
        labels.append(f'Distilled wins ({dist_wins})')
        sizes.append(dist_wins)
        colors.append('#27ae60')
    if ties > 0:
        labels.append(f'Ties ({ties})')
        sizes.append(ties)
        colors.append('#95a5a6')

    if sizes:
        wedges, texts, autotexts = ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.0f%%',
                                            startangle=90, textprops={'fontsize': 10})
        ax2.set_title('(b) Overall Winner Distribution')
    else:
        ax2.text(0.5, 0.5, 'No valid scores', ha='center', va='center')

    plt.suptitle(
        'Downstream Task Verification\n'
        '1B reads Original vs Distilled → answers questions → 3B judges blind',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    out_path = os.path.join(out_dir, "wiki-downstream-verification.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Plot → {out_path}")

    # ========================================================
    # Full report
    # ========================================================
    report_path = os.path.join(out_dir, "wiki-downstream-verification.txt")
    with open(report_path, 'w') as f:
        f.write("Downstream Task Verification Report\n")
        f.write("=" * 70 + "\n\n")

        if valid:
            f.write(f"Average Original score:  {avg_orig:.1f} / 5\n")
            f.write(f"Average Distilled score: {avg_dist:.1f} / 5\n")
            f.write(f"Original wins: {orig_wins}  |  Distilled wins: {dist_wins}  |  Ties: {ties}\n\n")

        for r in results:
            f.write(f"{'─' * 70}\n")
            f.write(f"Title: {r['title']}\n\n")
            f.write(f"QUESTIONS:\n{r['questions']}\n\n")
            f.write(f"ANSWERS FROM ORIGINAL ({r['orig_len']} chars):\n{r['answers_orig']}\n\n")
            f.write(f"ANSWERS FROM DISTILLED ({r['distill_len']} chars):\n{r['answers_dist']}\n\n")
            f.write(f"JUDGE (3B, blind):\n{r['judgment']}\n\n")
            f.write(f"Original score: {r['orig_score']}  |  Distilled score: {r['dist_score']}  |  Winner: {r['winner']}\n\n")

    print(f"  ✅ Report → {report_path}")


if __name__ == "__main__":
    main()
