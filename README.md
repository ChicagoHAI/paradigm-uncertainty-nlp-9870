# Conceptual Crossroads Workspace

Small-scale study testing whether paradigm-level prompt conflicts yield different GPT-2 activation dynamics than path-level ambiguity (ChaosNLI). Full methodology and results live in `REPORT.md`.

## Key Findings
- Paradigm prompts increased layer-to-layer persistence by ~0.005 cosine units (Cohen's d≈1.97; Holm-adjusted p<3e-21).
- Locality coefficients dropped by ~0.175 for paradigm prompts, indicating more distributed activation energy even after controlling for token length.
- Globality ratios were slightly lower for paradigm prompts before accounting for sequence length; regression showed no significant difference once length was included (p≈0.81).
- Strong correlations between sequence length and all metrics highlight prompt-length confounds that future work must balance out.

## Reproducing Results
1. Create/activate the uv environment (already defined via `pyproject.toml`):
   ```bash
   uv venv
   source .venv/bin/activate
   uv sync
   ```
2. Run the activation study (CPU-only default):
   ```bash
   python scripts/run_activation_experiment.py --device cpu
   ```
3. All metrics, plots, and summaries will refresh under `results/`.

## File Structure
- `resources.md` – dataset/literature reconnaissance notes from Phase 0.
- `planning.md` – detailed experimental plan.
- `scripts/run_activation_experiment.py` – end-to-end pipeline (data loading, GPT-2 inference, metrics, plots).
- `research_workspace/activation_pipeline.py` – prompt builders + activation analyzer utilities.
- `results/` – CSV/Parquet metrics, plots, qualitative samples, and statistical summaries.
- `REPORT.md` – comprehensive research report.

## References
- DailyDilemmas: Chiu et al., 2024 (arXiv:2410.02683).
- ChaosNLI: Zhou et al., 2022 (ACL Findings).
