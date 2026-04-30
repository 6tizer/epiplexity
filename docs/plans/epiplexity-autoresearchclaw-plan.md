# Epiplexity + AutoResearchClaw 整合计划

更新时间：2026-04-30

## 策略：先 A 后 B

### Phase A：轻量借用（Phase 4 完成后）
- 安装 AutoResearchClaw
- 用它的文献搜索功能，找到跟 epiplexity 相关的已有研究
- 用它的实验设计建议，补 Phase 4 缺失的统计方法：
  - Fleiss' Kappa（三裁判一致性）
  - 置信区间 / p 值
  - 争议样本分析
- 输出：Phase 4 补丁 + 改进版分析脚本

### Phase B：完整流程（数据跑好后）
- 把 Phase 1-4 全部数据喂给 AutoResearchClaw
- 走完整 23 步 pipeline：
  - 自动补文献综述
  - 补 baseline 和对照组
  - 自动统计分析
  - 生成 LaTeX 论文
- co-pilot 模式，关键节点人工参与
- 输出：可投稿的学术论文

### Phase 5：自动 Prompt 优化（后续）
- 借鉴 AutoResearch 的自动循环思路
- 让 AI 自动试不同蒸馏 prompt，一夜找到最优策略
- 详见：epiplexity-autoresearch-idea.md

## 工具信息
- 仓库：https://github.com/aiming-lab/AutoResearchClaw
- 版本：v0.4.0（2026-04-01）
- 安装：`pip install -e . && researchclaw setup && researchclaw init`
- 配置：`config.arc.yaml`，需配 API key
- 支持 GPU/MPS/CPU（Mac Studio 可用 MPS）
