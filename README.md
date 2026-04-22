# Epiplexity: Measuring Knowledge Learnability Through Model-Size Perplexity Gaps

> Does making text "easier to read" actually help you learn more from it?  
> Short answer: **No.** And we can prove it.

## What is this?

This repository contains the code, data, and paper for the **Epiplexity** experiment — a study of information density, knowledge distillation, and the paradox of readability.

**Core finding:** When a language model rewrites a complex article into simpler language, the small model's perplexity drops by ~95%. But when tested on actual knowledge extraction (question answering), the simplified version produces **less accurate** answers (3.5/5 vs 4.5/5 for originals).

## The Experiments

| # | Experiment | What it tests | Key result |
|---|-----------|---------------|------------|
| 1 | **Wiki Scan** | Rank 193 articles by information density | Perplexity spans 2 orders of magnitude (24–177) |
| 2 | **Distillation** | Rewrite top-5 densest articles in simple language | 1B perplexity drops ~82% average |
| 3 | **Dilution Control** | Strip filler from distilled version, re-test | Core knowledge is genuinely simpler (not just diluted) |
| 4 | **Downstream QA** | Does distilled text transfer knowledge better? | **No.** Original articles win 2/4, tie 1, lose 1 |

## Repo Structure

```
epiplexity/
├── PAPER.md                          # Full paper in Markdown
├── README.md                         # This file
├── figures/                          # Generated plots
│   ├── epiplexity-wiki-all.png       # Full 193-article scan
│   ├── wiki-distillation-result.png  # Before/after distillation
│   ├── wiki-distillation-verification.png  # Dilution control
│   └── wiki-downstream-verification.png    # QA task results
├── scripts/
│   ├── wiki_scan_all.py              # Experiment 1: Full scan
│   ├── wiki_distill.py               # Experiment 2: Distillation
│   ├── wiki_distill_verify.py        # Experiment 3: Dilution control
│   └── wiki_downstream_verify.py     # Experiment 4: QA evaluation
├── results/
│   ├── wiki-epiplexity-ranking.txt   # Full 193-article ranking
│   ├── wiki-distillation-report.txt  # Distillation details
│   ├── wiki-distillation-verification.txt  # Dilution analysis
│   └── wiki-downstream-verification.txt    # QA scores + judge output
└── LICENSE                           # MIT
```

## Quick Start

### Prerequisites

```bash
pip install mlx mlx-lm matplotlib numpy
```

### Run the experiments

```bash
# 1. Scan all articles (requires Wiki corpus)
python scripts/wiki_scan_all.py

# 2. Distill top-5 articles
python scripts/wiki_distill.py

# 3. Verify (true distillation vs dilution)
python scripts/wiki_distill_verify.py

# 4. Downstream QA task
python scripts/wiki_downstream_verify.py
```

**Hardware:** All experiments run on Apple Silicon (Mac mini M4, 16GB). Total time for all 4 experiments: ~10 minutes.

## The Paradox in One Table

| Article | 1B PPL Original | 1B PPL Distilled | PPL Reduction | QA Score: Orig | QA Score: Distilled | Winner |
|---------|-----------------|-------------------|---------------|----------------|---------------------|--------|
| 虚拟卡风控 | 176.6 | 15.0 | -91.5% | 4 | 4 | Tie |
| AEO Engine | 153.7 | 32.5 | -78.9% | **5** | 3 | Original |
| AI CRM | 139.1 | 11.2 | -91.9% | **5** | 2 | Original |
| SkillsBench | 126.3 | 30.2 | -76.1% | — | — | Tie |
| 投委会模拟 | 115.5 | 31.2 | -73.0% | 4 | **5** | Distilled |

**Perplexity drops dramatically. Accuracy goes the other way.**

## Why This Matters

Most LLM applications optimize for fluency (low perplexity). This work suggests that for knowledge transfer, fluency can be counterproductive — the rewriting process introduces the model's biases and dilutes the signal.

If you're building RAG systems, knowledge bases, or educational tools, consider keeping the original dense text alongside any simplified version.

## Paper

Full paper: [PAPER.md](PAPER.md)

## Citation

```bibtex
@misc{epiplexity2026,
  title={Epiplexity: Measuring Knowledge Learnability Through Model-Size Perplexity Gaps},
  author={Tizer L},
  year={2026},
  url={https://github.com/6tizer/epiplexity}
}
```

## License

MIT
