#!/usr/bin/env python3
"""
Phase 4: Multi-Domain Cross-Judge Validation
=============================================
- 40 articles from 8 domains (Chinese Wikipedia)
- 3 distillation strategies with fact-preservation constraints
- 1B answers questions from each version
- 3 judges score: DeepSeek V4 Flash, Ollama qwen-claude-fixed, OpenRouter Claude Haiku 4.5
- Checkpoint save after each article
"""

import os, re, time, json, random
import numpy as np
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

OUT_DIR = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
CHECKPOINT = os.path.join(OUT_DIR, "phase4-checkpoint.json")
ARTICLES_FILE = os.path.expanduser("~/epiplexity_demo/phase4_domain_articles.json")

# ═══════════════════════════════════════════════════════════════════
# Optimized Distillation Prompts (with fact-preservation constraints)
# ═══════════════════════════════════════════════════════════════════

DISTILL_PROMPTS = {
    "A_optimized": (
        "请用通俗易懂的语言重写以下文章。"
        "重要约束：1.必须保留原文中所有具体数据、专有名词、关键事实 "
        "2.不得添加原文没有的信息或观点 3.保持原文核心论点和结构 "
        "4.对专业术语用括号加注通俗解释。只输出重写后的文本。",
        0.7, 600
    ),
    "B_sentence": (
        "请逐句处理以下文章：对每个句子，如果包含生僻术语或复杂表达，替换为通俗说法；"
        "如果已经通俗易懂，保持原样不变。"
        "重要约束：1.逐句处理，不得合并或拆分句子 2.保留所有具体数据和事实 "
        "3.不得添加原文没有的内容。只输出处理后的文本。",
        0.3, 600
    ),
    "C_annotated": (
        "在以下文章的每段后面添加注释段落（用【注释】标记），解释该段中的专业术语和复杂概念。"
        "重要约束：1.原文逐字保留，不得改动 2.注释只解释原文已有内容，不得引入新观点 "
        "3.每段注释控制在2-3句以内。输出原文加注释。",
        0.3, 800
    ),
}

# ═══════════════════════════════════════════════════════════════════
# Llama chat format helpers
# ═══════════════════════════════════════════════════════════════════

def ask_mlx(model, tokenizer, system_msg, user_msg, max_tokens=300, temp=0.3):
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    sampler = make_sampler(temp=temp)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False).strip()

def distill_article(model, tokenizer, title, body, strategy_key):
    system_msg, temp, max_tok = DISTILL_PROMPTS[strategy_key]
    snippet = body[:800]
    return ask_mlx(model, tokenizer, system_msg, f"标题：{title}\n\n{snippet}", max_tokens=max_tok, temp=temp)

def generate_qa_api(title, body):
    """Generate QA pairs via DeepSeek API (much better Chinese than 3B Llama)."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    snippet = body[:800]
    prompt = f"""根据以下文本，生成5道事实核查问答题。

要求：
1. 每道题必须是一个具体的、可以用简短答案回答的问题（不要出判断题或开放式问题）
2. 答案必须在原文中直接找到
3. 覆盖文本的不同方面

文本标题：{title}

文本内容：
{snippet}

严格按以下格式输出，每行一题：
Q1: 问题内容 || A1: 答案内容
Q2: 问题内容 || A2: 答案内容
Q3: 问题内容 || A3: 答案内容
Q4: 问题内容 || A4: 答案内容
Q5: 问题内容 || A5: 答案内容"""

    try:
        req = urllib.request.Request("https://api.deepseek.com/chat/completions",
            data=json.dumps({"model":"deepseek-v4-flash","messages":[{"role":"user","content":prompt}],"max_tokens":400,"temperature":0.3}).encode(),
            headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"})
        resp = urllib.request.urlopen(req, timeout=30)
        text = json.loads(resp.read())["choices"][0]["message"]["content"].strip()
        return parse_qa(text)
    except Exception as e:
        print(f"  ⚠ QA API error: {str(e)[:80]}")
        return []

def parse_qa(text):
    pairs = []
    for line in text.split('\n'):
        line = line.strip()
        if '||' in line and ('Q' in line[:5]):
            parts = line.split('||')
            if len(parts) >= 2:
                q = re.sub(r'^Q\d+\s*:\s*', '', parts[0].strip())
                a = re.sub(r'^A\d+\s*:\s*', '', parts[1].strip())
                if q and a:
                    pairs.append((q, a))
    return pairs[:5]

def answer_qa(model, tokenizer, text, qa_pairs):
    questions = '\n'.join([f"Q{i+1}: {q}" for i, (q, _) in enumerate(qa_pairs)])
    return ask_mlx(model, tokenizer,
        "根据文本内容回答问题。每道题单独一行回答，格式：第1题：[你的答案]。如果文本中没有相关信息，回答\"未提及\"。",
        f"文本：\n{text}\n\n问题：\n{questions}", max_tokens=300, temp=0.3)

def parse_answers(text, n):
    answers = {}
    for line in text.split('\n'):
        # Try multiple formats: A1:, 第1题:, 1., 1)
        for pattern in [
            r'^[Aa](\d+)\s*[：:]\s*(.+)',
            r'^第(\d+)题\s*[：:]\s*(.+)',
            r'^(\d+)\s*[.、)]\s*(.+)',
        ]:
            m = re.match(pattern, line.strip())
            if m:
                idx = int(m.group(1))
                ans = m.group(2).strip()
                if idx not in answers:  # keep first match
                    answers[idx] = ans
                break
    return [answers.get(i+1, "N/A") for i in range(n)]

# ═══════════════════════════════════════════════════════════════════
# Three Judge Clients
# ═══════════════════════════════════════════════════════════════════

import urllib.request
from dotenv import load_dotenv
load_dotenv(os.path.expanduser("~/.hermes/.env"))

def judge_deepseek(question, correct_answer, given_answer):
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    prompt = f"你是严格的评分员。\n问题：{question}\n正确答案：{correct_answer}\n学生回答：{given_answer}\n评分（0=完全错误，1=部分正确，2=完全正确）：\n只输出JSON：{{\"score\":0或1或2,\"reason\":\"一句话\"}}"
    try:
        req = urllib.request.Request("https://api.deepseek.com/chat/completions",
            data=json.dumps({"model":"deepseek-v4-flash","messages":[{"role":"user","content":prompt}],"max_tokens":100,"temperature":0.1}).encode(),
            headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"})
        resp = urllib.request.urlopen(req, timeout=20)
        text = json.loads(resp.read())["choices"][0]["message"]["content"].strip()
        return _parse_judge_json(text, "DeepSeek-V4-Flash")
    except Exception as e:
        return {"judge": "DeepSeek-V4-Flash", "score": -1, "reason": str(e)[:80]}

def judge_ollama(question, correct_answer, given_answer):
    prompt = f"你是严格的评分员。\n问题：{question}\n正确答案：{correct_answer}\n学生回答：{given_answer}\n评分（0=完全错误，1=部分正确，2=完全正确）：\n只输出JSON：{{\"score\":0或1或2,\"reason\":\"一句话\"}}"
    try:
        req = urllib.request.Request("http://localhost:11434/api/chat",
            data=json.dumps({"model":"qwen-claude-fixed:latest","messages":[{"role":"user","content":prompt}],"stream":False,"options":{"temperature":0.1,"num_predict":200}}).encode(),
            headers={"Content-Type":"application/json"})
        resp = urllib.request.urlopen(req, timeout=120)
        text = json.loads(resp.read()).get("message",{}).get("content","").strip()
        if "<think" in text:
            idx = text.find(">")
            if idx >= 0: text = text[idx+1:].strip()
        return _parse_judge_json(text, "Ollama-qwen-claude")
    except Exception as e:
        return {"judge": "Ollama-qwen-claude", "score": -1, "reason": str(e)[:80]}

def judge_openrouter(question, correct_answer, given_answer):
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    prompt = f"Strict grader.\nQuestion: {question}\nCorrect answer: {correct_answer}\nStudent answer: {given_answer}\nScore (0=wrong, 1=partial, 2=correct):\nOutput ONLY JSON: {{\"score\":0 or 1 or 2,\"reason\":\"one sentence\"}}"
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps({"model":"anthropic/claude-haiku-4.5","messages":[{"role":"user","content":prompt}],"max_tokens":100,"temperature":0.1}).encode(),
            headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"})
        resp = urllib.request.urlopen(req, timeout=20)
        text = json.loads(resp.read())["choices"][0]["message"]["content"].strip()
        return _parse_judge_json(text, "OpenRouter-Haiku4.5")
    except Exception as e:
        return {"judge": "OpenRouter-Haiku4.5", "score": -1, "reason": str(e)[:80]}

def _parse_judge_json(text, judge_name):
    if "{" in text and "}" in text:
        try:
            r = json.loads(text[text.index("{"):text.rindex("}")+1])
            return {"judge": judge_name, "score": int(r.get("score", -1)), "reason": r.get("reason", "")}
        except:
            pass
    return {"judge": judge_name, "score": -1, "reason": f"Parse failed: {text[:60]}"}

ALL_JUDGES = [judge_deepseek, judge_ollama, judge_openrouter]

# ═══════════════════════════════════════════════════════════════════
# Checkpoint
# ═══════════════════════════════════════════════════════════════════

def load_checkpoint():
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as f:
            return json.load(f)
    return []

def save_checkpoint(data):
    with open(CHECKPOINT, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def is_done(ckpt, domain, title):
    return any(i.get("domain")==domain and i.get("title")==title for i in ckpt)

# ═══════════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("=" * 60)
    print("Phase 4: Multi-Domain Cross-Judge Validation")
    print("=" * 60)

    # Load articles
    with open(ARTICLES_FILE) as f:
        domain_articles = json.load(f)
    total = sum(len(v) for v in domain_articles.values())
    print(f"Loaded {total} articles from {len(domain_articles)} domains")

    # Load models
    print("Loading MLX models...")
    print("  1B (reader)...", end=" ", flush=True)
    model_1b, tok_1b = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print("OK")
    print("  3B (distiller/QA gen)...", end=" ", flush=True)
    model_3b, tok_3b = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    print("OK")

    # Load checkpoint
    results = load_checkpoint()
    done_count = len(results)
    print(f"Checkpoint: {done_count} articles already done\n")

    processed = 0
    for domain, articles in domain_articles.items():
        for article in articles:
            title = article["title"]
            body = article["text"]
            if isinstance(body, dict):
                body = body.get("text", str(body))

            if is_done(results, domain, title):
                print(f"  [SKIP] {domain}/{title}")
                continue

            print(f"\n[{domain}] {title} ({len(body)} chars)")
            item = {"domain": domain, "title": title, "text_len": len(body), "versions": {}}

            # Step 1: Generate QA pairs from 3B
            qa_pairs = generate_qa_api(title, body)
            if len(qa_pairs) < 2:
                print(f"  ⚠ Only {len(qa_pairs)} QA pairs, skipping")
                continue
            item["qa_pairs"] = [{"q": q, "a": a} for q, a in qa_pairs]
            print(f"  QA: {len(qa_pairs)} pairs generated")

            # Step 2: Answer from original text using 1B
            orig_answers_raw = answer_qa(model_1b, tok_1b, body, qa_pairs)
            orig_answers = parse_answers(orig_answers_raw, len(qa_pairs))

            # Step 3: Distill with 3 strategies + answer from each
            for strat_key in ["A_optimized", "B_sentence", "C_annotated"]:
                distilled = distill_article(model_3b, tok_3b, title, body, strat_key)
                if not distilled or len(distilled) < 20:
                    print(f"  ⚠ {strat_key}: distillation too short, skipping")
                    continue

                dist_answers_raw = answer_qa(model_1b, tok_1b, distilled, qa_pairs)
                dist_answers = parse_answers(dist_answers_raw, len(qa_pairs))

                # Step 4: Three judges score each Q&A pair
                scores = {"original": [], "distilled": []}
                for qi, (question, correct) in enumerate(qa_pairs):
                    orig_a = orig_answers[qi] if qi < len(orig_answers) else "N/A"
                    dist_a = dist_answers[qi] if qi < len(dist_answers) else "N/A"

                    q_scores_orig = []
                    q_scores_dist = []
                    for judge_fn in ALL_JUDGES:
                        s_orig = judge_fn(question, correct, orig_a)
                        s_dist = judge_fn(question, correct, dist_a)
                        q_scores_orig.append(s_orig)
                        q_scores_dist.append(s_dist)
                        time.sleep(0.3)  # rate limit

                    scores["original"].append(q_scores_orig)
                    scores["distilled"].append(q_scores_dist)

                item["versions"][strat_key] = {
                    "distilled_text": distilled[:500],
                    "scores": scores
                }

                # Quick summary
                orig_total = sum(s["score"] for qs in scores["original"] for s in qs if s["score"] >= 0)
                dist_total = sum(s["score"] for qs in scores["distilled"] for s in qs if s["score"] >= 0)
                n_scores = sum(1 for qs in scores["original"] for s in qs if s["score"] >= 0)
                orig_pct = orig_total / max(n_scores, 1) * 100 / 2
                dist_pct = dist_total / max(n_scores, 1) * 100 / 2
                print(f"  {strat_key}: orig={orig_pct:.0f}% distill={dist_pct:.0f}%")

            # Save checkpoint
            results.append(item)
            save_checkpoint(results)
            processed += 1
            elapsed = time.time() - t0
            print(f"  ✓ Saved ({processed} new, {elapsed:.0f}s elapsed)")

    # Final save
    elapsed = time.time() - t0
    total_done = len(results)
    print(f"\n{'='*60}")
    print(f"Done! {total_done} articles processed in {elapsed:.0f}s")
    print(f"Checkpoint: {CHECKPOINT}")

if __name__ == "__main__":
    main()
