"""
Phase 3 v3: 25 articles, batched in 2 rounds
==============================================
Round 1: 5 HIGH + 10 MID (15 articles)
Round 2: 10 LOW (10 articles)
Each round ~5 min. Total ~10 min.
"""

import os, re, time, sys, json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

ROUND = int(sys.argv[1]) if len(sys.argv) > 1 else 1  # 1 or 2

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
        tl = logits[0, i]
        ml = mx.max(tl)
        lse = mx.log(mx.sum(mx.exp(tl - ml))) + ml
        log_probs.append(float(tl[tokens[i + 1]] - lse))
    return np.exp(-np.mean(log_probs))


def ask(m, t, sys, usr, max_tokens=250, temp=0.3):
    p = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{sys}<|eot_id|><|start_header_id|>user<|end_header_id|>\n{usr}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    return generate(m, t, prompt=p, max_tokens=max_tokens, sampler=make_sampler(temp=temp), verbose=False).strip()


def main():
    print(f"  Phase 3 — Round {ROUND}")

    wiki_dir = "/Users/mac-mini/claude-workspace/wiki-export/wiki/concepts"
    ranking_path = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes/wiki-epiplexity-ranking.txt")
    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    cache_path = os.path.join(out_dir, f"phase3-round{ROUND}.json")

    # Parse ranking
    ranked = []
    with open(ranking_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and line[0].isdigit():
                clean = re.sub(r'^\d+\s+', '', line)
                clean = re.sub(r'\s+\d+\.\d+.*$', '', clean).strip()
                nums = re.findall(r'(\d+\.\d+)', line)
                ppl1 = float(nums[0]) if nums else 0
                if clean:
                    ranked.append({'title': clean, 'ppl1': ppl1})

    if ROUND == 1:
        sample = [a for a in ranked if a['ppl1'] > 100][:5] + [a for a in ranked if 50 <= a['ppl1'] <= 100][:10]
    else:
        sample = [a for a in ranked if a['ppl1'] < 50][:10]

    print(f"  Sample: {len(sample)} articles")

    print("  Loading models...")
    m1, t1 = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    m3, t3 = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    m8, t8 = load("mlx-community/Llama-3.1-8B-Instruct-4bit")
    print("  All models loaded")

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

        # Generate questions
        qa = ask(m3, t3,
            "Generate 5 factual questions with verifiable answers from this text. Format:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nQ3: ...\nA3: ...\nQ4: ...\nA4: ...\nQ5: ...\nA5: ...",
            f"Title: {title}\n\n{body[:500]}", max_tokens=300, temp=0.3)
        qs = '\n'.join(re.findall(r'Q\d+:.*', qa))

        # Distill 2 strategies
        da = ask(m3, t3, "Rewrite in simple language with analogies. Keep ALL key info. Output text only.",
                 f"Title: {title}\n\n{body[:500]}", max_tokens=350, temp=0.7)
        db = ask(m3, t3, "Keep original structure. Only replace jargon with plain equivalents. No extra sentences.",
                 f"Title: {title}\n\n{body[:500]}", max_tokens=350, temp=0.3)

        # 1B answers
        ao = ask(m1, t1, "Answer based ONLY on text. Format: A1: ... A2: ... etc.",
                 f"TEXT:\n{body}\n\n{qs}\n\nANSWERS:", max_tokens=180, temp=0.2)
        aa = ask(m1, t1, "Answer based ONLY on text. Format: A1: ... A2: ... etc.",
                 f"TEXT:\n{da}\n\n{qs}\n\nANSWERS:", max_tokens=180, temp=0.2)
        ab = ask(m1, t1, "Answer based ONLY on text. Format: A1: ... A2: ... etc.",
                 f"TEXT:\n{db}\n\n{qs}\n\nANSWERS:", max_tokens=180, temp=0.2)

        # 8B judge all at once
        judge_input = f"CORRECT:\n{qa}\n\n"
        judge_input += f"--- Original ---\n{ao}\n--- A-Rewrite ---\n{aa}\n--- B-Translate ---\n{ab}\n\n"
        j = ask(m8, t8,
            "Fact-check each version's answers. For each, judge Q1-Q5 as CORRECT, PARTIAL, or WRONG.\nFormat per line:\nOriginal: Q1=CORRECT Q2=PARTIAL Q3=WRONG ...\nA-Rewrite: Q1=... Q2=... ...\nB-Translate: Q1=... Q2=... ...",
            judge_input, max_tokens=200, temp=0.1)

        vs = {}
        for vn in ['Original', 'A-Rewrite', 'B-Translate']:
            sc = []
            # Look in lines following the version header
            in_section = False
            for line in j.split('\n'):
                line_s = line.strip()
                # Check for section headers: "--- Original ---" or "Original:"
                if vn in line_s:
                    in_section = True
                    # Also check if scores are on the same line
                    for tok in re.findall(r'(CORRECT|PARTIAL|WRONG)', line_s, re.IGNORECASE):
                        tu = tok.upper()
                        sc.append(1.0 if tu == 'CORRECT' else 0.5 if tu == 'PARTIAL' else 0.0)
                    continue
                if in_section:
                    # Stop at next section header
                    if line_s.startswith('---') or any(v in line_s for v in ['Original', 'A-Rewrite', 'B-Translate']):
                        if vn not in line_s:
                            in_section = False
                            continue
                    # Extract scores from this line
                    for tok in re.findall(r'(CORRECT|PARTIAL|WRONG)', line_s, re.IGNORECASE):
                        tu = tok.upper()
                        sc.append(1.0 if tu == 'CORRECT' else 0.5 if tu == 'PARTIAL' else 0.0)
                    # Also match Q1: CORRECT format
                    for tok in re.findall(r'(?:Q\d+:?\s*)(CORRECT|PARTIAL|WRONG)', line_s, re.IGNORECASE):
                        tu = tok.upper()
                        sc.append(1.0 if tu == 'CORRECT' else 0.5 if tu == 'PARTIAL' else 0.0)
            if not sc:
                sc = [0] * 5
            tot = sum(sc)
            mx_p = max(len(sc), 1)
            pct = tot / mx_p * 100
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
    print(f"\n  Round {ROUND} done: {len(results)} articles in {total_time:.0f}s")

    # Save intermediate results
    with open(cache_path, 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  Saved → {cache_path}")


if __name__ == "__main__":
    main()
