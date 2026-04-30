"""
Epiplexity with Real LLM Observers
====================================

Use locally downloaded LLMs (Llama 3.2 1B & 3B) to compute
perplexity on different Chinese text types.

Plus: OpenRouter GPT-4o-mini as a "strong observer" comparison.

Core idea: perplexity = how surprised the model is by the text
  - Low perplexity  → model sees through the structure → LOW epiplexity for this observer
  - High perplexity → model finds it hard to predict    → HIGH epiplexity for this observer
"""

import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import mlx.core as mx
from mlx_lm import load
from mlx_lm.utils import TokenizerWrapper

# ============================================================
# Text samples
# ============================================================

TEXTS = {
    "News": {
        "text": (
            "据央视新闻报道，国务院总理今日在人民大会堂会见外国来宾。"
            "双方就经贸合作、气候变化等议题进行了深入交流。"
            "总理表示，中国将继续推进高水平对外开放，欢迎各国企业来华投资兴业。"
            "外方代表高度评价中国经济社会发展取得的成就，期待进一步加强互利合作。"
            "会谈后，双方共同签署了多项合作协议，涵盖科技、教育、文化等领域。"
        ),
        "desc": "新闻报道",
        "color": "#3498db",
    },
    "Science": {
        "text": (
            "量子纠缠是量子力学中最引人注目的现象之一。"
            "当两个粒子发生纠缠后，无论它们相距多远，对其中一个粒子的测量都会瞬间影响另一个粒子的状态。"
            "爱因斯坦曾将这种现象称为'鬼魅般的超距作用'。"
            "然而，贝尔不等式的实验验证表明，量子纠缠确实存在，且不能用经典物理来解释。"
            "如今，量子纠缠已成为量子计算和量子通信的核心资源。"
            "中国在量子通信领域取得了重大突破，成功发射了世界首颗量子科学实验卫星墨子号。"
        ),
        "desc": "科普文章",
        "color": "#2ecc71",
    },
    "Social Media": {
        "text": (
            "哈哈哈哈今天吃了家新开的火锅店太好吃了！！！"
            "强烈推荐他们家的毛肚和鹅肠 真的是绝绝子！！！"
            "而且价格也超级便宜 两个人才花了一百多 "
            "下次一定要带朋友们再来吃 "
            "话说今天天气也太好了吧 适合出去逛街 "
            "有没有人知道附近还有什么好吃的地方推荐一下呀～"
        ),
        "desc": "社交媒体",
        "color": "#e67e22",
    },
    "AI Generated": {
        "text": (
            "人工智能的发展已经深刻改变了我们的生活方式。"
            "从智能手机中的语音助手到自动驾驶技术，AI正在各个领域展现出强大的能力。"
            "特别是近年来，大语言模型的出现让AI能够理解和生成自然语言，"
            "这不仅提高了工作效率，也为创意产业带来了新的可能性。"
            "然而，我们也需要关注AI发展中的伦理问题，"
            "确保技术的进步能够造福全人类，而不是加剧社会不平等。"
            "未来，人机协作将成为常态，我们需要学会与AI共同成长。"
        ),
        "desc": "AI 生成文本",
        "color": "#9b59b6",
    },
    "Classic Literature": {
        "text": (
            "我与父亲不相见已二年余了，我最不能忘记的是他的背影。"
            "那年冬天，祖母死了，父亲的差使也交卸了，正是祸不单行的日子。"
            "我从北京到徐州，打算跟着父亲奔丧回家。"
            "到徐州见着父亲，看见满院狼藉的东西，又想起祖母，不禁簌簌地流下眼泪。"
            "父亲说，事已如此，不必难过，好在天无绝人之路！"
            "回家变卖典质，父亲还了亏空；又借钱办了丧事。"
            "这些日子，家中光景很是惨淡，一半为了丧事，一半为了父亲赋闲。"
        ),
        "desc": "经典文学（朱自清）",
        "color": "#e74c3c",
    },
}


# ============================================================
# Perplexity computation with local MLX models
# ============================================================

def compute_perplexity(model, tokenizer, text, max_length=512):
    """Compute perplexity of text under the model.
    
    Lower perplexity = model predicts text easily = LOW epiplexity for this observer
    Higher perplexity = model struggles = HIGH epiplexity for this observer
    """
    tokens = tokenizer.encode(text)
    if len(tokens) > max_length:
        tokens = tokens[:max_length]
    
    input_ids = mx.array([tokens])
    
    # Forward pass — get logits for each position
    logits = model(input_ids)
    
    # For each position i, logits[i] predicts token[i+1]
    # Perplexity = exp(average of -log P(token[i+1] | tokens[:i+1]))
    log_probs = []
    for i in range(len(tokens) - 1):
        # logits[0, i] are the predictions for position i+1
        token_logit = logits[0, i]
        # log softmax
        max_logit = mx.max(token_logit)
        log_sum_exp = mx.log(mx.sum(mx.exp(token_logit - max_logit))) + max_logit
        log_prob = token_logit[tokens[i + 1]] - log_sum_exp
        log_probs.append(float(log_prob))
    
    avg_neg_log_prob = -np.mean(log_probs)
    perplexity = np.exp(avg_neg_log_prob)
    
    return perplexity, log_probs


# ============================================================
# OpenRouter perplexity
# ============================================================

def compute_perplexity_openrouter(text, model_name="openai/gpt-4o-mini"):
    """Compute perplexity via OpenRouter by asking the model to repeat the text."""
    import urllib.request
    
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        # Try loading from .env
        env_path = os.path.expanduser("~/.hermes/.env")
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    if line.startswith("OPENROUTER_API_KEY="):
                        api_key = line.strip().split("=", 1)[1]
                        break
    
    if not api_key:
        return None, None
    
    # Use a prompt that makes the model generate the text
    # Then measure logprobs of generated tokens
    prompt = f"请原样重复以下文本，不加任何额外内容：\n\n{text}"
    
    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": len(text) * 2,
        "logprobs": True,
        "top_logprobs": 1,
        "temperature": 0,
    }).encode()
    
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    )
    
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
        
        choice = result["choices"][0]
        lp = choice.get("logprobs", {})
        
        if not lp or not lp.get("content"):
            return None, None
        
        log_probs = [tok["logprob"] for tok in lp["content"]]
        if log_probs:
            avg_neg = -np.mean(log_probs)
            perplexity = np.exp(avg_neg)
            return perplexity, log_probs
    except Exception as e:
        print(f"    OpenRouter error: {e}")
    
    return None, None


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Epiplexity with Real LLM Observers")
    print("=" * 60)
    
    # Load local models
    models_to_test = [
        ("Llama 3.2 1B (本地)", "mlx-community/Llama-3.2-1B-Instruct-4bit"),
        ("Llama 3.2 3B (本地)", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
    ]
    
    loaded_models = []
    for name, model_id in models_to_test:
        print(f"\n  Loading {name}...")
        t0 = time.time()
        model, tokenizer = load(model_id)
        elapsed = time.time() - t0
        print(f"    Loaded in {elapsed:.1f}s")
        loaded_models.append((name, model, tokenizer))
    
    # Add OpenRouter model
    openrouter_model = ("GPT-4o-mini (OpenRouter)", None)
    
    all_results = {}  # {text_name: {model_name: perplexity}}
    
    for text_name, info in TEXTS.items():
        text = info["text"]
        desc = info["desc"]
        print(f"\n{'─' * 50}")
        print(f"  {text_name} ({desc})")
        print(f"  {len(text)} chars")
        print(f"{'─' * 50}")
        
        all_results[text_name] = {}
        
        # Local models
        for model_name, model, tokenizer in loaded_models:
            t0 = time.time()
            ppl, log_probs = compute_perplexity(model, tokenizer, text)
            elapsed = time.time() - t0
            all_results[text_name][model_name] = ppl
            print(f"    {model_name:30s}  perplexity={ppl:8.2f}  ({elapsed:.1f}s)")
        
        # OpenRouter
        or_name = openrouter_model[0]
        print(f"    {or_name:30s}  querying API...")
        t0 = time.time()
        ppl, _ = compute_perplexity_openrouter(text)
        elapsed = time.time() - t0
        if ppl is not None:
            all_results[text_name][or_name] = ppl
            print(f"    {or_name:30s}  perplexity={ppl:8.2f}  ({elapsed:.1f}s)")
        else:
            print(f"    {or_name:30s}  (logprobs not available)")
    
    # ========================================================
    # Visualization
    # ========================================================
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    text_names = list(all_results.keys())
    model_names = list(all_results[text_names[0]].keys())
    
    # (a) Grouped bar chart
    ax = axes[0, 0]
    x = np.arange(len(text_names))
    width = 0.8 / len(model_names)
    
    for i, mn in enumerate(model_names):
        ppls = [all_results[tn].get(mn, 0) for tn in text_names]
        offset = (i - len(model_names)/2 + 0.5) * width
        color = ["#e74c3c", "#3498db", "#2ecc71"][i % 3]
        bars = ax.bar(x + offset, ppls, width, label=mn, color=color, alpha=0.85)
        for bar, val in zip(bars, ppls):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f'{val:.0f}', ha='center', fontsize=7, fontweight='bold')
    
    ax.set_xticks(x)
    short_labels = [TEXTS[tn]["desc"] for tn in text_names]
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_ylabel('Perplexity (lower = more predictable)')
    ax.set_title('(a) Perplexity by Text Type & Observer')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    
    # (b) Heatmap
    ax = axes[0, 1]
    data = np.array([[all_results[tn].get(mn, 0) for tn in text_names] for mn in model_names])
    im = ax.imshow(data, cmap='RdYlGn_r', aspect='auto')
    ax.set_xticks(range(len(text_names)))
    ax.set_xticklabels(short_labels, fontsize=8, rotation=30, ha='right')
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels([mn.split('(')[0].strip() for mn in model_names], fontsize=9)
    ax.set_title('(b) Perplexity Heatmap')
    
    for i in range(len(model_names)):
        for j in range(len(text_names)):
            val = data[i, j]
            if val > 0:
                ax.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=9, fontweight='bold')
    
    plt.colorbar(im, ax=ax, label='Perplexity')
    
    # (c) Observer comparison for each text
    ax = axes[1, 0]
    colors = ["#e74c3c", "#3498db", "#2ecc71"]
    for i, mn in enumerate(model_names):
        ppls = [all_results[tn].get(mn, 0) for tn in text_names]
        ax.plot(range(len(text_names)), ppls, 'o-', label=mn, color=colors[i % 3], linewidth=2, markersize=8)
    ax.set_xticks(range(len(text_names)))
    ax.set_xticklabels(short_labels, fontsize=8, rotation=30, ha='right')
    ax.set_ylabel('Perplexity')
    ax.set_title('(c) How observer strength changes perception')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # (d) "Epiplexity gap" = how much more structure weaker observer sees
    ax = axes[1, 1]
    if len(model_names) >= 2:
        weak = model_names[0]
        strong = model_names[-1]
        gaps = []
        for tn in text_names:
            w = all_results[tn].get(weak, 1)
            s = all_results[tn].get(strong, 1)
            gaps.append(w / max(s, 0.1))
        
        bar_colors = [TEXTS[tn]["color"] for tn in text_names]
        bars = ax.bar(short_labels, gaps, color=bar_colors, alpha=0.85)
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Equal perception')
        ax.set_ylabel(f'Perplexity Ratio ({weak.split("(")[0].strip()} / {strong.split("(")[0].strip()})')
        ax.set_title('(d) "Epiplexity Gap" — How much more the weak observer sees')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_xticklabels(short_labels, fontsize=8, rotation=30, ha='right')
        
        for bar, g in zip(bars, gaps):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{g:.2f}x', ha='center', fontsize=9, fontweight='bold')
    
    plt.suptitle(
        'Epiplexity with Real LLMs\n'
        'Different observers see different amounts of structure in the same text',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    
    out_dir = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Hermes")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "epiplexity-llm.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved → {out_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n  {'Text Type':15s}", end="")
    for mn in model_names:
        print(f"  {mn.split('(')[0].strip():>12s}", end="")
    print()
    print("  " + "-" * (15 + 14 * len(model_names)))
    
    for tn in text_names:
        desc = TEXTS[tn]["desc"]
        print(f"  {desc:15s}", end="")
        for mn in model_names:
            ppl = all_results[tn].get(mn, 0)
            print(f"  {ppl:>12.1f}", end="")
        print()
    
    if len(model_names) >= 2:
        print(f"\n  Epiplexity Gap (weak/strong):")
        weak = model_names[0]
        strong = model_names[-1]
        for tn in text_names:
            w = all_results[tn].get(weak, 1)
            s = all_results[tn].get(strong, 1)
            ratio = w / max(s, 0.1)
            print(f"    {TEXTS[tn]['desc']:15s}  {ratio:.2f}x")
    
    print("-" * 60)


if __name__ == "__main__":
    main()
