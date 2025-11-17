# Planning: Conceptual Crossroads Study

## Research Question
Do prompts that embed paradigm-level conflicts elicit more persistent and globally distributed activation patterns across GPT-2 layers compared to prompts that merely induce path-level uncertainty (e.g., ambiguous entailment cases)?

## Background and Motivation
Token-wise uncertainty metrics (entropy, logit variance) often conflate different causes. Prior work on ChaosNLI (Zhou et al., 2022) shows disagreement that often stems from localized reasoning ambiguities. DailyDilemmas (Chiu et al., 2024) captures value-theoretic conflicts, suggesting qualitatively different competition. Understanding whether these cases produce distinguishable internal dynamics would enable better uncertainty decomposition and prompt design for safety-critical LMs.

## Hypothesis Decomposition
1. **Activation Persistence Hypothesis**: Paradigm-conflict prompts yield higher cross-layer similarity between mean hidden states (reflecting persistent conceptual competition) than path-uncertain prompts.
2. **Globality Hypothesis**: Paradigm conflicts drive higher alignment among token representations within early/mid layers (global signatures) compared to path uncertainty, which should remain localized.
3. **Locality / Peakiness Hypothesis**: Path-level uncertainty exhibits higher token-level norm variance (few positions dominate), whereas paradigm conflicts distribute activation energy more evenly.

Independent variable: prompt type (paradigm vs path). Dependent variables: persistence metric, globality metric, locality metric derived from GPT-2 hidden states.

## Proposed Methodology

### Approach
Use GPT-2 small (124M) for tractable CPU inference with full hidden states. Construct two prompt sets: (a) 80 DailyDilemmas moral-conflict prompts (paradigm-level); (b) 80 ChaosNLI MNLI items with low Gini (high disagreement) representing path uncertainty. Capture per-layer activations via Hugging Face `transformers` and compute the defined metrics per prompt.

### Experimental Steps
1. **Data acquisition** – load both datasets via `datasets` library, filter English text fields, and sample target counts with fixed seed.
2. **Prompt templating** – convert each entry into a consistent question form (values for dilemmas vs premise/hypothesis for NLI) to control for length.
3. **Model + instrumentation** – load GPT-2 with `output_hidden_states=True`, disable gradient tracking, and run prompts in batches (size ≤4) to keep CPU manageable; capture last hidden states per layer.
4. **Metric computation** – for each prompt/layer, compute: (i) persistence as average cosine between adjacent layer-mean vectors; (ii) globality as ratio of ||mean token vector|| to mean token norm; (iii) locality as coefficient of variation of token norms. Aggregate across layers and summarize per prompt.
5. **Statistical testing** – compare distributions using Welch’s t-test (assume approx. normal via CLT, but verify with Shapiro on subsamples) and bootstrap confidence intervals. Adjust for multiple tests using Holm-Bonferroni.
6. **Visualization** – boxplots + violin or ridge plots showing metric distributions per condition; optionally layer-wise curves using averaged values.
7. **Error analysis** – inspect top/bottom prompts per metric to qualitatively verify assumptions.

### Baselines
- Primary baseline: path-level uncertainty prompts (ChaosNLI) vs paradigm-level (DailyDilemmas).
- Internal baseline: compare with shuffled labels via permutation test to ensure metrics capture signal beyond random splits.

### Evaluation Metrics
- **Layer Persistence Score (LPS)**: Mean cosine similarity between adjacent layer-average activations. Higher implies more persistent global signatures.
- **Globality Ratio (GR)**: `||mean_token|| / mean(||token||)` per layer, averaged, indicating how aligned tokens are (1 → identical vectors).
- **Locality Coefficient (LC)**: Coefficient of variation of token L2 norms. Higher values imply localized spikes; expectation is lower for paradigm conflicts.
- Secondary: Sequence length control (mean tokens) to ensure effects not confounded by length.

### Statistical Analysis Plan
- For each metric, compute group means ± std and bootstrap 95% CI (10k resamples).
- Use Welch’s t-test (α = 0.05) between paradigm and path groups; confirm via Mann-Whitney U if normality violated.
- Apply Holm-Bonferroni correction across the three primary metrics.
- Report effect sizes (Cohen’s d) and include permutation test (1k runs) to ensure observed difference unlikely by chance.

## Expected Outcomes
- Supporting hypothesis: Paradigm prompts show significantly higher LPS and GR, and lower LC compared to path prompts. Visualizations show separated distributions.
- Refuting hypothesis: Metrics overlap substantially or trend opposite direction; would suggest either metrics mis-specified or paradigm/path distinction not reflected in GPT-2 activations.

## Timeline and Milestones
1. **Environment & data setup (20 min)** – install dependencies, download datasets, templating scripts.
2. **Instrumentation (30 min)** – implement GPT-2 activation extraction + metrics.
3. **Experiments (30 min)** – run batched inference + save raw activations/metrics.
4. **Analysis & visualization (30 min)** – compute stats/tests, plot results.
5. **Documentation (25 min)** – draft REPORT/README.
Buffer (~15 min) reserved for debugging/permutation tests.

## Potential Challenges
- CPU inference latency → mitigate with small batch sizes and caching hidden states to disk.
- Sequence length differences across datasets – will log lengths and possibly down-sample or truncate to equal lengths.
- Metrics might be sensitive to prompt length; will regress metrics against length to control.
- API/logging cost for permutation/bootstrapping – ensure vectorized operations.

## Success Criteria
- Cleanly executed pipeline with saved metrics + plots under `results/`.
- Statistical comparison performed with documented significance/effect sizes.
- REPORT.md articulates whether findings support hypothesis, referencing exact metrics/plots.
- Code reproducible via README instructions (uv environment, run script/notebook) with deterministic sampling (seeded).
