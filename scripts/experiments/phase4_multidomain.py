#!/usr/bin/env python3
"""
Phase 4: Multi-Domain Cross-Judge Validation

- Download multi-domain Chinese Wikipedia articles
- Apply optimized distillation with fact-preservation constraint
- Three judges: DeepSeek V4 Flash, qwen-claude-fixed (Ollama), Claude Haiku 4.5 (OpenRouter)
- Compare consistency across judges and domains
"""

import os
import json
import time
import random
import urllib.request
import argparse
from datetime import datetime
from collections import defaultdict

# ── Config ──────────────────────────────────────────────────────────────────

OUT_DIR = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
CHECKPOINT_FILE = os.path.join(OUT_DIR, "phase4-checkpoint.json")
RESULTS_FILE = os.path.join(OUT_DIR, "phase4-results.json")
REPORT_FILE = os.path.join(OUT_DIR, "phase4-report.md")

# Domains to sample from (Wikipedia category keywords)
DOMAIN_KEYWORDS = {
    "历史": ["历史", "朝代", "战争", "古代", "帝国"],
    "医学": ["医学", "疾病", "药物", "生理", "解剖"],
    "法律": ["法律", "宪法", "刑法", "民法", "诉讼"],
    "地理": ["地理", "气候", "地形", "河流", "山脉"],
    "文学": ["文学", "小说", "诗歌", "作家", "戏剧"],
    "科学": ["物理", "化学", "生物", "天文", "数学"],
    "经济": ["经济", "金融", "市场", "贸易", "货币"],
    "哲学": ["哲学", "逻辑", "伦理", "形而上学", "认识论"],
}

SAMPLES_PER_DOMAIN = 5   # articles per domain
MIN_TEXT_LEN = 200       # minimum text length
MAX_TEXT_LEN = 3000      # maximum text length

# ── Optimized Distillation Prompts ──────────────────────────────────────────

DISTILL_PROMPTS = {
    "A_optimized": """请用通俗易懂的语言重写以下文章。

重要约束：
1. 必须保留原文中所有具体数据、专有名词、关键事实
2. 不得添加原文没有的信息或观点
3. 保持原文的核心论点和结构
4. 对专业术语用括号加注通俗解释

原文：
{article}""",

    "B_sentence": """请逐句处理以下文章：对每个句子，如果包含生僻术语或复杂表达，替换为通俗说法；如果已经通俗易懂，保持原样不变。

重要约束：
1. 逐句处理，不得合并或拆分句子
2. 保留所有具体数据和事实
3. 不得添加原文没有的内容

原文：
{article}""",

    "C_annotated": """请在以下文章的每段后面添加注释段落（用【注释】标记），解释该段中的专业术语和复杂概念。原文内容不得做任何修改。

重要约束：
1. 原文逐字保留，不得改动
2. 注释只解释原文已有内容，不得引入新观点
3. 每段注释控制在 2-3 句以内

原文：
{article}"""
}

# ── Judge API Clients ──────────────────────────────────────────────────────

class JudgeClient:
    """Base class for judge clients"""
    def __init__(self, name):
        self.name = name
    
    def score(self, question, answer, max_retries=2):
        """Score an answer to a question. Returns dict with score and reasoning."""
        raise NotImplementedError


class DeepSeekJudge(JudgeClient):
    def __init__(self):
        super().__init__("DeepSeek-V4-Flash")
        from dotenv import load_dotenv
        load_dotenv(os.path.expanduser("~/.hermes/.env"))
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    
    def score(self, question, answer, max_retries=2):
        prompt = f"""你是一个严格的评分员。请评估以下回答的质量。

问题：{question}

回答：{answer}

评分标准（0-2分）：
- 0分：完全错误或无关
- 1分：部分正确，有遗漏或小错误
- 2分：完全正确，包含所有关键信息

请只输出一个 JSON 对象：{{"score": <0或1或2>, "reason": "<一句话解释>"}}"""

        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(
                    "https://api.deepseek.com/chat/completions",
                    data=json.dumps({
                        "model": "deepseek-chat",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 200,
                        "temperature": 0.1
                    }).encode(),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    }
                )
                resp = urllib.request.urlopen(req, timeout=30)
                r = json.loads(resp.read())
                text = r["choices"][0]["message"]["content"].strip()
                # Parse JSON from response
                if "{" in text and "}" in text:
                    result = json.loads(text[text.index("{"):text.rindex("}")+1])
                    return {"judge": self.name, "score": int(result.get("score", -1)), "reason": result.get("reason", "")}
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return {"judge": self.name, "score": -1, "reason": f"API error: {str(e)[:100]}"}
        return {"judge": self.name, "score": -1, "reason": "Max retries exceeded"}


class OllamaJudge(JudgeClient):
    def __init__(self, model="qwen-claude-fixed:latest"):
        super().__init__(f"Ollama-{model.split(':')[0]}")
        self.model = model
        self.url = "http://localhost:11434/api/chat"
    
    def score(self, question, answer, max_retries=2):
        prompt = f"""你是一个严格的评分员。请评估以下回答的质量。

问题：{question}

回答：{answer}

评分标准（0-2分）：
- 0分：完全错误或无关
- 1分：部分正确，有遗漏或小错误
- 2分：完全正确，包含所有关键信息

请只输出一个 JSON 对象：{{"score": <0或1或2>, "reason": "<一句话解释>"}}"""

        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(
                    self.url,
                    data=json.dumps({
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "options": {"temperature": 0.1, "num_predict": 200}
                    }).encode(),
                    headers={"Content-Type": "application/json"}
                )
                resp = urllib.request.urlopen(req, timeout=120)
                r = json.loads(resp.read())
                text = r.get("message", {}).get("content", "").strip()
                # Strip thinking tags if present
                if "<think" in text:
                    # Find content after </think >
                    idx = text.find(">")
                    if idx >= 0:
                        text = text[idx+1:].strip()
                if "{" in text and "}" in text:
                    result = json.loads(text[text.index("{"):text.rindex("}")+1])
                    return {"judge": self.name, "score": int(result.get("score", -1)), "reason": result.get("reason", "")}
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return {"judge": self.name, "score": -1, "reason": f"API error: {str(e)[:100]}"}
        return {"judge": self.name, "score": -1, "reason": "Max retries exceeded"}


class OpenRouterJudge(JudgeClient):
    def __init__(self, model="anthropic/claude-haiku-4.5"):
        super().__init__(f"OpenRouter-{model.split('/')[-1]}")
        self.model = model
        from dotenv import load_dotenv
        load_dotenv(os.path.expanduser("~/.hermes/.env"))
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
    
    def score(self, question, answer, max_retries=2):
        prompt = f"""You are a strict grader. Evaluate this answer.

Question: {question}

Answer: {answer}

Scoring (0-2):
- 0: Completely wrong or irrelevant
- 1: Partially correct, missing details or minor errors
- 2: Completely correct, all key information present

Output ONLY a JSON object: {{"score": <0 or 1 or 2>, "reason": "<one sentence>"}}"""

        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=json.dumps({
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 200,
                        "temperature": 0.1
                    }).encode(),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    }
                )
                resp = urllib.request.urlopen(req, timeout=30)
                r = json.loads(resp.read())
                text = r["choices"][0]["message"]["content"].strip()
                if "{" in text and "}" in text:
                    result = json.loads(text[text.index("{"):text.rindex("}")+1])
                    return {"judge": self.name, "score": int(result.get("score", -1)), "reason": result.get("reason", "")}
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return {"judge": self.name, "score": -1, "reason": f"API error: {str(e)[:100]}"}
        return {"judge": self.name, "score": -1, "reason": "Max retries exceeded"}


# ── Checkpoint Management ──────────────────────────────────────────────────

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return []

def save_checkpoint(data):
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def is_completed(checkpoint, domain, title):
    for item in checkpoint:
        if item.get("domain") == domain and item.get("title") == title:
            return True
    return False


# ── Main Pipeline ──────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Phase 4: Multi-Domain Cross-Judge Validation")
    print(f"Time: {datetime.now().isoformat()}")
    print("=" * 60)
    
    # TODO: Step 1 - Load multi-domain articles
    # TODO: Step 2 - Apply distillation with optimized prompts
    # TODO: Step 3 - Generate QA pairs
    # TODO: Step 4 - Three judges score all answers
    # TODO: Step 5 - Analyze cross-judge consistency
    
    print("\n[INFO] Script skeleton ready. Full implementation in next iteration.")


if __name__ == "__main__":
    main()
