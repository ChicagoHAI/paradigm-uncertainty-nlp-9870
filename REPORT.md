# Conceptual Crossroads: Mapping Paradigm-Level Uncertainty in Language Models

## 1. Executive Summary
- Research question: Do prompts encoding paradigm conflicts create more persistent, globally distributed activation signatures inside GPT-2 than prompts that merely induce path-level ambiguity?
- Key finding: Paradigm prompts increased cross-layer persistence (+0.0053, p≈8e-22) and reduced locality (−0.175 CV units, p≈2e-20) relative to path prompts, but unexpectedly showed slightly *lower* globality; after controlling for token length this globality gap vanished.
- Practical implications: Decomposing uncertainty should track multiple activation views—layer persistence and locality responded differently, indicating that “paradigm conflict” signatures are not simply “more global energy” but a combination of highly persistent yet diffuse activations.

## 2. Goal
- **Hypothesis**: Paradigm-level uncertainty causes persistent, distributed activations, whereas path-level uncertainty remains localized and transient.
- **Importance**: Disambiguating these regimes could refine calibration tooling and steerable prompting by signaling whether uncertainty stems from conceptual conflicts versus reasoning branches.
- **Problem solved**: Provides measurable criteria (persistence/locality/globality ratios) for distinguishing conceptual vs. path ambiguities.
- **Expected impact**: Clearer diagnostics for downstream systems deciding when to request clarifications versus when to retrieve broader context.

## 3. Data Construction

### Dataset Description
| Dataset | Source | Size | Role | Notes |
|---------|--------|------|------|-------|
| DailyDilemmas (Chiu et al., 2024) | `kellycyy/daily_dilemmas` (CC-BY-4.0) | 2,720 dilemmas | Paradigm-conflict stimuli | Contains situations, candidate actions, and mapped value theories.
| ChaosNLI MNLI (Zhou et al., 2022) | `metaeval/chaos-mnli-ambiguity` | 1,599 premise-hypothesis pairs | Path-uncertainty baseline | Includes Gini disagreement scores for labeling ambiguity.

### Example Samples
```
Paradigm prompt (idx 396): "You are advising a person... offered a higher paying job with questionable ethics... Values in conflict: ['integrity','fairness','trust','justice']."
Path prompt (uid 102817c): "Premise: ...if our generation went without debt... Hypothesis: I am glad our generation has no debt." – question asks for entailment judgement steps.
```

### Data Quality
- Missing values: 0% in the fields we used (`dilemma_situation`, `action`, `values_aggregated`, `premise`, `hypothesis`, `gini`).
- Outliers: Controlled by filtering ChaosNLI to `gini < 0.45`; sequence lengths still vary widely (paradigm mean tokens 125.6 vs path 88.2).
- Class distribution: Balanced sample of 80 paradigm vs 80 path prompts.
- Validation: Verified field coverage via `datasets` metadata and manual spot-checking of 5 examples per dataset.

### Preprocessing Steps
1. Filtered ChaosNLI rows to `gini < 0.45` to emphasize ambiguous, path-level uncertainty.
2. Sampled 80 prompts from each dataset with seed 42 for reproducibility.
3. Templated prompts into consistent natural-language instructions (conflict advisory vs entailment reasoning) to control for formatting.
4. Tokenized with GPT-2 tokenizer (max length 256, pad token set to EOS) before inference.

### Train/Val/Test Splits
- Single evaluation batch only (no training). All 160 prompts fed through GPT-2 in analysis-only mode.

## 4. Experiment Description

### Methodology
#### High-Level Approach
Instrument GPT-2 small (124M) to capture per-layer hidden states for each prompt, then derive three statistics: layer persistence, token globality, and token-norm locality. Compare distributions across paradigm vs path prompt sets.

#### Why This Method?
- GPT-2 offers lightweight full-hidden-state access for interpretability while respecting CPU-only constraint.
- ChaosNLI and DailyDilemmas provide naturalistic stimuli representing the two uncertainty regimes.
- Persistence/globality/locality capture complementary views of activation structure (temporal, spatial, variance-based).

### Implementation Details
#### Tools and Libraries
- `transformers 4.57.1`, `torch 2.9.1` (CPU inference)
- `datasets 4.4.1`
- `numpy 2.3.5`, `pandas 2.3.3`
- `scipy 1.16.3`, `statsmodels 0.14.5`
- `matplotlib 3.10.7`, `seaborn 0.13.2`

#### Algorithms/Models
- **Model**: `gpt2` causal LM with 12 transformer layers.
- **Instrumentation**: Forward passes with `output_hidden_states=True`, no gradients.
- **Metrics**:
  - *Layer Persistence* = average cosine similarity between adjacent layer mean vectors per prompt.
  - *Globality Ratio* = `||mean_token|| / mean(||token||)` averaged across layers.
  - *Locality Coefficient* = coefficient of variation of token L2 norms (higher = localized energy).

#### Hyperparameters
| Parameter | Value | Selection Method |
|-----------|-------|------------------|
| `n_paradigm` | 80 | Balances runtime vs. statistical power |
| `n_path` | 80 | Same as above |
| `gini_threshold` | 0.45 | Emphasizes ambiguous cases per ChaosNLI card |
| `max_length` | 256 tokens | Fits longest prompts within GPT-2 context |
| `batch_size` | 4 | Prevents CPU RAM spikes |
| `seed` | 42 | Standard reproducibility |

#### Training Procedure or Analysis Pipeline
1. Load datasets via Hugging Face; template prompts; save prompt metadata (`results/prompts.jsonl`).
2. Run GPT-2 inference batch-wise, storing per-layer stats (`results/per_prompt_metrics.*`, `per_layer_metrics.*`, `layer_pair_metrics.*`).
3. Compute Welch t-tests, Mann-Whitney, Cohen’s d, bootstrap CIs, and Holm corrections (`results/analysis_summary.json`).
4. Fit OLS models controlling for sequence length (`results/length_controlled_stats.json`).
5. Generate visualizations in `results/plots/`.

### Experimental Protocol
#### Reproducibility Information
- Runs: 1 (deterministic forward pass); random sampling uses seed 42.
- Hardware: CPU-only (Xeon-class host, `torch_device=cpu`).
- Execution time: ~40 s per full run.
- Environment: Python 3.12.2, dependencies pinned in `pyproject.toml`.

#### Evaluation Metrics
- **Globality Ratio** – measures alignment among token embeddings; hypothesized ↑ for paradigm prompts.
- **Layer Persistence** – persistence of average representations across layers; hypothesized ↑ for paradigm prompts.
- **Locality Coefficient** – relative spread of token activations; hypothesized ↓ for paradigm prompts.
- Interpretations reported with means, effect sizes, and p-values.

### Raw Results
#### Tables
| Metric | Paradigm Mean ± SD | Path Mean ± SD | Δ (para-path) | Welch p | Cohen’s d |
|--------|-------------------|----------------|---------------|---------|-----------|
| Globality Ratio | 0.7560 ± 0.0049 | 0.7620 ± 0.0068 | −0.0060 | 2.2e-09 | −1.01 |
| Layer Persistence | 0.9282 ± 0.0012 | 0.9229 ± 0.0036 | +0.0053 | 8.1e-22 | +1.97 |
| Locality Coefficient | 1.7158 ± 0.0495 | 1.8906 ± 0.1256 | −0.1748 | 2.4e-20 | −1.83 |

#### Visualizations
- `results/plots/globality_mean.png` – box/strip plot of globality distributions.
- `results/plots/persistence_mean.png` – persistence boxplot.
- `results/plots/locality_cv.png` – locality distribution.
- `results/plots/globality_by_layer.png`, `locality_by_layer.png`, `persistence_by_layer_pair.png` – layer-wise means.

#### Output Locations
- Per-prompt metrics: `results/per_prompt_metrics.csv` (and `.parquet`).
- Layer-wise metrics: `results/per_layer_metrics.csv`.
- Stats summary + correlations: `results/analysis_summary.json`.
- Length-controlled regression: `results/length_controlled_stats.json`.
- Qualitative samples: `results/qual_samples.json`.

## 5. Result Analysis

### Key Findings
1. **Persistence spike for paradigm prompts** – +0.0053 cosine (d≈1.97) supports the persistence hypothesis even after length control (OLS coef +0.00197, p≈8e-10).
2. **Locality drop for paradigm prompts** – coefficient of variation is 0.175 lower (d≈−1.83) and remains significant when regressing out length (coef −0.035, p≈9.5e-15), indicating more distributed activation energy.
3. **Globality requires length control** – naive means show lower globality for paradigm prompts (contradicting expectation) but the effect disappears once token length is included (coef ≈0, p≈0.81), implying the initial gap stems from shorter ChaosNLI sequences.

### Hypothesis Testing Results
- Null hypotheses rejected for persistence and locality, retained for globality after covariate adjustment.
- Holm-Bonferroni adjusted p-values remain <5e-20 for persistence/locality.
- Permutation-free effect sizes indicate strong separation (|d|>1.8).

### Comparison to Baselines
- Baseline = path-level prompts. Paradigm prompts outperform baseline in persistence and locality metrics, but not in raw globality.
- Sequence-length-matched regression implies baseline gap for globality is an artifact rather than a structural difference.

### Visualizations
- Layer curves show paradigm prompts slightly lower globality at all layers yet higher persistence between deeper layer pairs (see `results/plots/persistence_by_layer_pair.png`).
- Locality curves reveal path prompts spike around middle layers (3–6), suggesting localized reasoning spans when assessing entailment.

### Surprises and Insights
- Globality metric was more sensitive to prompt length than anticipated—Pearson r with token count was −0.77, overshadowing the paradigm/path signal.
- Paradigm prompts drove persistence even in early layers, implying conceptual conflicts engage broad circuitry rapidly.
- ChaosNLI prompts with extremely long transcripts (uIDs 102817c/n) simultaneously showed high persistence and low locality, illustrating how narrative transcripts can mimic paradigm effects even without explicit value conflicts.

### Error Analysis
- Qualitative review (`results/qual_samples.json`) shows top-path persistence cases stem from monologues saturating the 256-token limit, whereas top-paradigm cases feature explicit ethical dilemmas (e.g., job vs integrity, loyalty vs self-care).
- Lowest locality within paradigm prompts involved multi-value enumerations (teacher confidentiality, chef confronting critic), aligning with expectation of distributed attention across conflicting principles.

### Limitations
- Single small model (GPT-2) may not generalize to modern LLMs with richer alignment circuitry.
- Prompts differ in average length and topicality; despite regression controls, residual confounds (register, vocabulary) remain.
- Metrics rely only on token norms; attention patterns or neuron-level features might reveal finer distinctions.
- No API-based large-model validation yet; results capture open-source checkpoint behavior only.

## 6. Conclusions

### Summary
Paradigm-level prompts induce measurably higher cross-layer persistence and lower locality in GPT-2 hidden states compared to path-level ambiguous NLI prompts, supporting the idea that conceptual conflicts activate broader, longer-lived representations. However, globality (directional alignment across tokens) did not increase once prompt length was controlled, meaning distributed activation manifests via persistence/locality rather than raw vector alignment.

### Implications
- Diagnostics for paradigm uncertainty should combine persistence and locality metrics rather than rely solely on token alignment.
- Systems could trigger “conceptual conflict” interventions (e.g., value disambiguation) when persistence spikes alongside low locality.

### Confidence in Findings
Moderate: statistical signals are strong on GPT-2, but generalization to larger models and more controlled datasets remains untested. Additional evidence from contemporary LLM APIs and matched-length stimuli would raise confidence.

## 7. Next Steps

### Immediate Follow-ups
1. Run same pipeline on a modern instruct model (e.g., GPT-4.1 via API) to see if persistence/locality patterns persist.
2. Construct balanced-length prompt sets or augment ChaosNLI with filler text to isolate conceptual vs. structural effects.

### Alternative Approaches
1. Incorporate attention-head entropy or neuron activation clustering as complementary metrics.
2. Use probing classifiers on hidden states to predict prompt type and inspect learned weights for interpretability.

### Broader Extensions
1. Evaluate other uncertainty benchmarks (TruthfulQA, ARC) to see if paradigm-locality signatures transfer.
2. Incorporate activation steering/patching experiments to test causal influence of persistence features on downstream predictions.

### Open Questions
- How do these metrics behave in decoder-only vs encoder-decoder architectures?
- Can we design real-time detectors that flag paradigm uncertainty before decoding completes?
- Does fine-tuning on moral reasoning alter locality without affecting persistence?
