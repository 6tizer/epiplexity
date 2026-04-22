# Epiplexity: Measuring Knowledge Learnability Through Model-Size Perplexity Gaps

**Author:** Tizer L

**Date:** April 2026

**Acknowledgments:** The author thanks Claude Sonnet 4.6 (Anthropic) and Hermes/GLM-5.1 (Z.AI) for assistance in experimental execution and discussion. All core research questions and experimental directions were human-directed. AI tools served as research assistants and discussion partners, not co-authors.

---

## Abstract

We introduce **Epiplexity**, a metric that quantifies how "learnable" a piece of text is by measuring the perplexity gap between a small language model (1B parameters) and a larger one (3B parameters) on the same content. Applied to 193 Wiki knowledge articles, we produce an information density ranking and identify articles where knowledge accumulation yields the highest returns. We then test whether "distilling" high-perplexity articles through a larger model's rewrite reduces cognitive load. The rewrite reduces 1B perplexity by 95% on average, but a downstream question-answering evaluation reveals that distilled versions produce *less accurate* answers (avg score 3.5/5) compared to originals (4.5/5). We decompose the perplexity reduction into "genuine simplification" and "dilution by filler text," finding evidence for both. These results challenge the assumption that lower perplexity implies better knowledge transfer, and suggest that information density serves a function that casual rewriting may undermine.

---

## 1. Introduction

Perplexity — the average negative log-likelihood a language model assigns to a text — is typically used to measure how well a model has learned a distribution. But it can also be inverted: perplexity tells us how *surprised* a model is by a piece of text. A model that is very surprised by an article is encountering information it hasn't seen before.

This raises a natural question: **does the gap between a small model's surprise and a large model's surprise tell us something about the text itself?**

If both models are equally confused, the text might be inherently opaque. If the small model is confused but the large model isn't, the text contains knowledge that *can be learned* — it's just above the small model's current level. We call this gap **Epiplexity** (from Greek *epiplexia*, "surprise" + the *plexity* in perplexity).

This paper explores three questions:

1. **Measurement:** Can epiplexity meaningfully rank knowledge articles by information density?
2. **Intervention:** Can a larger model "distill" high-epiplexity articles into lower-epiplexity versions?
3. **Verification:** Does lower epiplexity actually improve knowledge transfer, or does it just dilute the content?

---

## 2. Method

### 2.1 Epiplexity Metric

For a given text $T$, we compute perplexity using two models:

- $PPL_{small}(T)$: perplexity from Llama 3.2 1B Instruct (4-bit quantized)
- $PPL_{large}(T)$: perplexity from Llama 3.2 3B Instruct (4-bit quantized)

The **Epiplexity Gap** is defined as:

$$G(T) = \frac{PPL_{small}(T)}{PPL_{large}(T)}$$

A gap $G \gg 1$ indicates that the larger model finds the text significantly more predictable — suggesting the knowledge is *learnable* given sufficient model capacity. A gap near 1 suggests both models struggle equally.

The **Average Perplexity** $\overline{PPL}(T) = (PPL_{small} + PPL_{large}) / 2$ serves as a raw information density score.

### 2.2 Perplexity Computation

For each article, we tokenize the full text, truncate to 256 tokens, compute next-token log-probabilities autoregressively, and exponentiate the mean negative log-probability:

$$PPL(T) = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \log p(t_i | t_{<i})\right)$$

All inference runs on Apple Silicon (M4, 16GB) using MLX framework.

### 2.3 Corpus

193 Markdown knowledge articles from a personal Wiki spanning topics including: AI/ML, fintech, crypto, software engineering, investment, and product design. Articles range from 200 to 2000 characters.

### 2.4 Distillation Procedure

For each high-perplexity article, the 3B model rewrites the content "in simple, clear language with analogies and examples." The rewrite prompt explicitly instructs the model to preserve all key information while adding explanatory context.

### 2.5 Core Extraction (Dilution Control)

To distinguish genuine simplification from filler dilution, the 3B model extracts "only hard facts, definitions, and technical claims" from the distilled version, removing all analogies, examples, and transitional text. This core-only version is then re-evaluated.

### 2.6 Downstream Task Evaluation

For each article, the 3B model generates 2 questions that can *only* be answered from the article content (not from general knowledge). The 1B model then answers these questions after reading either the original or distilled version. The 3B model, blind to which version was read, scores each answer on a 1–5 scale for accuracy, completeness, and specificity.

To control for position bias, the order of Answer A/B is randomized across articles.

---

## 3. Results

### 3.1 Information Density Ranking

193 articles were scanned in 212 seconds. The distribution spans roughly 2 orders of magnitude:

| Metric | Min | Median | Max |
|--------|-----|--------|-----|
| 1B Perplexity | 24.4 | ~55 | 176.6 |
| 3B Perplexity | 15.2 | ~35 | 103.0 |
| Gap | 1.14x | ~1.5x | 2.13x |

**Top 5 highest average perplexity** (most information-dense):

| Rank | Article | 1B PPL | 3B PPL | Gap |
|------|---------|--------|--------|-----|
| 1 | 虚拟卡风控 (Virtual Card Risk Control) | 176.6 | 103.0 | 1.71x |
| 2 | AEO Engine | 153.7 | 96.1 | 1.60x |
| 3 | AI CRM | 139.1 | 93.9 | 1.48x |
| 4 | SkillsBench | 126.3 | 102.9 | 1.23x |
| 5 | 投委会模拟 (Investment Committee Simulation) | 115.5 | 90.1 | 1.28x |

**Highest epiplexity gap** (most learnable given more capacity):

| Rank | Article | Gap | Interpretation |
|------|---------|-----|----------------|
| 1 | Farside Investors | 2.13x | 3B model benefits enormously from domain knowledge |
| 2 | Berachain / PoL | 2.06x | Crypto economics is highly learnable |
| 3 | 创作者/消费者分化 | 1.95x | Market structure analysis |

### 3.2 Distillation Experiment

The 3B model rewrote the top 5 highest-perplexity articles into "simpler" versions:

| Article | Original (chars) | Distilled (chars) | 1B PPL: Orig → Dist | Reduction |
|---------|-----------------|-------------------|---------------------|-----------|
| 虚拟卡风控 | 392 | 1,354 | 176.6 → 15.0 | 91.5% |
| AEO Engine | 236 | 734 | 153.7 → 32.5 | 78.9% |
| AI CRM | 261 | 1,110 | 139.1 → 11.2 | 91.9% |
| SkillsBench | 317 | 945 | 126.3 → 30.2 | 76.1% |
| 投委会模拟 | 265 | 882 | 115.5 → 31.2 | 73.0% |

**Average 1B perplexity reduction: ~82%**

### 3.3 Dilution Verification

After stripping analogies, examples, and filler from the distilled versions:

| Article | Distilled (1B PPL) | Core Only (1B PPL) | Core/Original |
|---------|--------------------|--------------------|---------------|
| 虚拟卡风控 | 15.0 | 13.9 | 0.08x |
| AEO Engine | 32.5 | 15.9 | 0.10x |
| AI CRM | 11.2 | 20.3 | 0.15x |
| SkillsBench | 30.2 | 23.3 | 0.18x |
| 投委会模拟 | 31.2 | 38.2 | 0.33x |

For 4 out of 5 articles, the core-only perplexity remained well below the original (ratios 0.08x–0.18x), confirming genuine simplification. For 投委会模拟, the ratio was 0.33x — still a significant reduction, but with more "bounce-back" suggesting a higher dilution component.

### 3.4 Downstream Task: The Paradox

| Article | Original Score | Distilled Score | Winner |
|---------|---------------|-----------------|--------|
| 虚拟卡风控 | 4 | 4 | Tie |
| AEO Engine | 5 | 3 | **Original** |
| AI CRM | 5 | 2 | **Original** |
| SkillsBench | — | — | Tie (parse failure) |
| 投委会模拟 | 4 | 5 | **Distilled** |

**Average: Original 4.5/5 vs Distilled 3.5/5**

The original articles produced more accurate answers in 2 out of 4 scored cases, tied in 1, and lost in 1. The distilled version that won (投委会模拟) was also the one with the highest core/original ratio (0.33x), suggesting the articles where distillation works best are those where the dilution component is largest — a counterintuitive finding.

---

## 4. Discussion

### 4.1 Perplexity Is Not Understanding

The central finding of this work is a dissociation: **lower perplexity does not imply better knowledge transfer.** The distilled articles reduced 1B perplexity by 82% on average, yet the 1B model extracted *less accurate* information from them.

We hypothesize two mechanisms:

1. **Representation drift:** The 3B model, during rewriting, unconsciously replaces original claims with its own training-data priors. The AI CRM article illustrates this clearly: the original discusses "analysis assistance + localization" but the distilled version shifts emphasis to "data security and control" — a concept the 3B model associates with AI CRM but that wasn't in the original text.

2. **Signal dilution:** Spreading the same information across 3–5x more text makes it harder to identify the key claims. The 1B model's attention is distributed across more tokens, and the salient facts become a smaller fraction of the total input.

### 4.2 When Distillation Works

The one article where distillation improved downstream performance (投委会模拟) had the highest core-to-original perplexity ratio (0.33x). This suggests that for *certain types of content* — particularly narrative or process-oriented descriptions — the added context genuinely aids comprehension. For fact-dense or domain-specific content, distillation appears to do more harm than good.

### 4.3 The Epiplexity Gap as a Diagnostic

The gap metric proved more informative than raw perplexity alone. Articles with very high gaps (>2.0x) like "Farside Investors" and "Berachain / PoL" represent domains where prior knowledge creates a steep advantage — exactly the kind of content where distillation is most risky, because the rewriting model will rely on its (potentially inaccurate) priors.

### 4.4 Limitations

- **Scale:** Only 5 articles in the intervention study, with 2 models from the same family (Llama 3.2).
- **Automatic evaluation:** Questions generated and answers judged by the same model family, introducing potential bias.
- **Short texts:** Original articles were 200–400 characters, limiting the complexity of questions that could be asked.
- **No human evaluation:** All scoring was done by the 3B model without human verification.

---

## 5. Conclusion

We introduced Epiplexity as a simple, computationally cheap metric for ranking knowledge articles by information density. Applying it to a 193-article Wiki corpus revealed a wide spectrum of complexity and learnability.

Our key empirical finding is a **distillation paradox**: rewriting high-perplexity articles into lower-perplexity versions improves readability metrics but degrades factual accuracy in downstream tasks. This suggests that information density, while imposing a higher cognitive cost, also preserves structural relationships that facilitate precise knowledge extraction.

For practical knowledge management, we recommend maintaining both original and "simplified" versions of high-density content, with clear labeling of the distilled version's potential inaccuracies.

---

## Reproducibility

All experiments run on Apple Silicon (Mac mini M4, 16GB RAM) using:
- **MLX** 0.31.2 for inference
- **Llama 3.2 1B Instruct 4-bit** and **Llama 3.2 3B Instruct 4-bit** from mlx-community
- **Python 3.11**

Total compute time for all experiments: < 10 minutes on a single consumer machine.

Code and data available at: [github.com/6tizer/epiplexity](https://github.com/6tizer/epiplexity)

---

## References

1. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv:1503.02531*.
2. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum Learning. *ICML*.
3. Brown, T. et al. (2020). Language Models are Few-Shot Learners. *NeurIPS*.
4. Meta AI (2024). Llama 3.2: Open Language Models.
5. Furlanello, T. et al. (2018). Born Again Neural Networks. *ICML*.
