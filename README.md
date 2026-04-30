# Epiplexity

**Measuring knowledge learnability through model-size perplexity gaps.**

Quantifies how "learnable" a piece of text is by measuring the perplexity gap between a small language model (1B) and a larger one (3B/8B) on the same content. Tests whether distilling knowledge through model rewriting improves downstream comprehension.

## Repository Structure

```
epiplexity/
├── PAPER.md                          # Full academic paper
├── scripts/                          # Experiment scripts
│   ├── wiki_scan_all.py              # Scan 193 Wiki articles (perplexity ranking)
│   ├── wiki_distill.py               # Knowledge distillation experiment
│   ├── wiki_distill_verify.py        # Dilution control experiment
│   ├── wiki_downstream_verify.py     # Downstream QA verification
│   ├── phase1_methodology.py         # Phase 1: methodology calibration
│   ├── phase1_multistrategy.py       # Phase 1: multi-strategy comparison
│   ├── phase2_baselines.py           # Phase 2: traditional baselines
│   ├── phase3_expanded.py            # Phase 3: expanded validation (29 articles)
│   ├── phase3_v2.py                  # Phase 3: refactored pipeline
│   ├── phase4_run.py                 # Phase 4: multi-domain × 3-judge validation
│   ├── phase4_visualize.py           # Phase 4: chart generation
│   ├── download_wiki_articles.py     # Download multi-domain Wiki articles
│   └── experiments/                  # Early exploration scripts
├── docs/
│   ├── reports/                      # Experiment reports (Phases 1–4)
│   ├── plans/                        # Follow-up plans (AutoResearch/AutoResearchClaw)
│   └── session-notes/
├── figures/                          # Charts and visualizations
├── results/
│   ├── checkpoints/                  # Phase 3/4 checkpoint data
│   └── rankings/                     # Perplexity ranking outputs
└── data/                             # External datasets
```

## Phases

| Phase | Scope | Key Finding |
|-------|-------|-------------|
| **1** | 5 articles, 3 distillation strategies | Sentence-level (B) and annotated (C) preserve facts best |
| **2** | 193 articles, 4 baseline metrics | Epiplexity correlates strongest with gzip compression (ρ=0.53) |
| **3** | 29 articles, stratified + 8B judge | Small-sample conclusions unreliable; plain rewrite actually wins |
| **4** | 38 articles, 8 domains, 3 judges | **All distillation strategies improve QA scores overall.** Domestic vs overseas judges 100% consistent. |

## Phase 4 Key Findings

- **Distillation improves QA scores across all three strategies** (A/B/C average increase: +60%/+68%/+67%).
- **Terminology-heavy domains (medical, economics) benefit the most** — small model comprehension gap is largest for dense texts.
- **Domestic (DeepSeek V4 Flash) and overseas (Claude Haiku 4.5) API judges agree 100%** on shared scored items — no systemic model bias.
- **Domain differences outweigh strategy differences** — choosing the right article type matters more than the specific distillation method.

## Quick Start

```bash
# Clone
git clone https://github.com/6tizer/epiplexity.git
cd epiplexity

# Setup (Python 3.10+, MLX on Apple Silicon)
python3 -m venv .venv && source .venv/bin/activate
pip install mlx mlx_lm numpy matplotlib scipy python-dotenv datasets

# Run Phase 4
# Requires DeepSeek API key in ~/.hermes/.env
source ~/.hermes/.env
python3 scripts/phase4_run.py

# Generate charts
python3 scripts/phase4_visualize.py
```

## License

MIT
