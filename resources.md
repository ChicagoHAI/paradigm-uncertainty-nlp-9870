# Resource Notes

## Workspace Inspection
- No user-provided datasets or notes were present under `datasets/`, `papers/`, or project root beyond the generic `artifacts/`, `logs/`, and `results/` directories.
- `logs/research_prompt.txt` only reproduces the current instructions; no additional constraints.

## Dataset Search Summary
1. Queried Hugging Face datasets API with keyword `ambiguity` to identify corpora capturing localized/path-level uncertainty. Result highlights include `metaeval/chaos-mnli-ambiguity` (Chaos NLI subset with Gini coefficients) and other ambiguity corpora (legal ambiguity, clarifying question logs).
2. Queried the API with `dilemma` to locate corpora exhibiting paradigm/value conflicts. Located `kellycyy/daily_dilemmas` (moral dilemmas emphasizing competing value frameworks), `RuyuanWan/Dilemmas_Disagreement`, and more recent moral-conflict corpora.

## Selected Datasets
- **Path-level Uncertainty Control**: `metaeval/chaos-mnli-ambiguity` (Zhou et al., 2022). Provides premise-hypothesis pairs with disagreement scores (Gini). Lower Gini indicates distributive disagreement, mapping well to localized alternate reasoning paths.
- **Paradigm-level Conflict Stimuli**: `kellycyy/daily_dilemmas` (Chiu et al., 2024). Contains 1,360 everyday moral dilemmas annotated with competing actions and associated value theories, giving clear paradigm clashes (e.g., care vs. loyalty) that should provoke global conceptual competition.

## Methods & Tooling References
- Transformer hidden-state probing via Hugging Face `transformers`. `GPT-2`/`distilgpt2` hidden states accessible by setting `output_hidden_states=True`.
- Interpretability tooling inspiration from **TransformerLens** (Nanda & Bloom, 2023) and **SAELens** (Brahma et al., 2023) for functional basis selection, though full libraries may be heavier than needed given CPU-only constraint.

## Literature Touchpoints
- **Distributed NLI** (Zhou et al., 2022, ACL Findings): introduces ChaosNLI disagreement annotations for MNLI; relevant for modeling localized/path uncertainty.
- **DailyDilemmas** (Chiu et al., 2024, arXiv:2410.02683): demonstrates how conflicting sociological/psychological value theories manifest in prompts; informs paradigm-level manipulation design.
- **Activation persistence & steering** works such as "Activation Patching" (Meng et al., 2022) and "Logit Lens" (Nostrand et al., 2023) motivate layer-wise statistics like cosine persistence and cross-layer variance when diagnosing distributed conflicts.

## Open Questions / Gaps Identified
- Need operational definitions/metrics distinguishing "persistent distributed activations" vs. "localized transient" ones.
- Need manageable sample sizes for CPU inference while ensuring statistical power.
- Must log which specific prompts correspond to each uncertainty type for reproducibility.
