from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from scipy import stats

from research_workspace.activation_pipeline import (
    ActivationAnalyzer,
    PromptExample,
    build_paradigm_prompts,
    build_path_prompts,
    save_json,
    set_seed,
)

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"


METRIC_SPECS = {
    "globality_mean": {
        "label": "Globality Ratio",
        "description": "Alignment between tokens (higher => more global activation)",
    },
    "persistence_mean": {
        "label": "Layer Persistence",
        "description": "Average cosine similarity of adjacent layer means",
    },
    "locality_cv": {
        "label": "Locality Coefficient",
        "description": "Coefficient of variation of token norms (higher => localized energy)",
    },
}


def bootstrap_ci(group_a: np.ndarray, group_b: np.ndarray, n: int = 5000, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        sample_a = rng.choice(group_a, size=len(group_a), replace=True)
        sample_b = rng.choice(group_b, size=len(group_b), replace=True)
        diffs.append(sample_a.mean() - sample_b.mean())
    lower, upper = np.percentile(diffs, [2.5, 97.5])
    return [float(lower), float(upper)]


def cohen_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    var_a = group_a.var(ddof=1)
    var_b = group_b.var(ddof=1)
    pooled = ((len(group_a) - 1) * var_a + (len(group_b) - 1) * var_b) / (len(group_a) + len(group_b) - 2)
    return float((group_a.mean() - group_b.mean()) / np.sqrt(pooled + 1e-12))


def holm_correction(p_values: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    for idx, (name, p_val) in enumerate(items):
        adj = min(1.0, (m - idx) * p_val)
        adjusted[name] = adj
    return adjusted


def plot_metric(df: pd.DataFrame, metric: str, label: str, path: Path) -> None:
    plt.figure(figsize=(6, 4))
    sns.boxplot(
        data=df,
        x="prompt_type",
        y=metric,
        hue="prompt_type",
        palette="Set2",
        dodge=False,
        legend=False,
    )
    sns.stripplot(
        data=df,
        x="prompt_type",
        y=metric,
        color="black",
        size=3,
        jitter=0.2,
        alpha=0.6,
    )
    plt.xlabel("Prompt Type")
    plt.ylabel(label)
    plt.title(label)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300)
    plt.close()


def plot_layer_curves(df: pd.DataFrame, value_col: str, ylabel: str, path: Path) -> None:
    plt.figure(figsize=(7, 4))
    sns.lineplot(data=df, x="layer", y=value_col, hue="prompt_type", marker="o")
    plt.xlabel("Layer")
    plt.ylabel(ylabel)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300)
    plt.close()


def plot_persistence_pairs(df: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(7, 4))
    sns.lineplot(data=df, x="layer_from", y="persistence", hue="prompt_type", marker="o")
    plt.xlabel("Layer (from)")
    plt.ylabel("Persistence (cosine)")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300)
    plt.close()


def collect_prompts(n_paradigm: int, n_path: int, seed: int) -> List[PromptExample]:
    paradigm = build_paradigm_prompts(n_paradigm, seed)
    path_prompts = build_path_prompts(n_path, seed=seed)
    return paradigm + path_prompts


def summarize_metrics(per_prompt_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    holm_inputs: Dict[str, float] = {}
    for metric in METRIC_SPECS:
        group_stats = per_prompt_df.groupby("prompt_type")[metric].agg(["mean", "std", "count"])
        paradigm_vals = per_prompt_df.loc[per_prompt_df["prompt_type"] == "paradigm", metric].values
        path_vals = per_prompt_df.loc[per_prompt_df["prompt_type"] == "path", metric].values
        t_stat, p_val = stats.ttest_ind(paradigm_vals, path_vals, equal_var=False)
        mann_u, mann_p = stats.mannwhitneyu(paradigm_vals, path_vals, alternative="two-sided")
        diff = float(paradigm_vals.mean() - path_vals.mean())
        summary[metric] = {
            "paradigm_mean": float(group_stats.loc["paradigm", "mean"]),
            "path_mean": float(group_stats.loc["path", "mean"]),
            "paradigm_std": float(group_stats.loc["paradigm", "std"]),
            "path_std": float(group_stats.loc["path", "std"]),
            "difference": diff,
            "welch_t": float(t_stat),
            "welch_p": float(p_val),
            "mann_u": float(mann_u),
            "mann_p": float(mann_p),
            "cohen_d": cohen_d(paradigm_vals, path_vals),
            "bootstrap_ci": bootstrap_ci(paradigm_vals, path_vals),
        }
        holm_inputs[metric] = p_val
    adjusted = holm_correction(holm_inputs)
    for metric, adj_p in adjusted.items():
        summary[metric]["holm_p"] = adj_p
    return summary


def length_correlations(per_prompt_df: pd.DataFrame) -> Dict[str, float]:
    results = {}
    for metric in METRIC_SPECS:
        corr, p_val = stats.pearsonr(per_prompt_df[metric], per_prompt_df["sequence_length"])
        results[metric] = {
            "pearson_r": float(corr),
            "pearson_p": float(p_val),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paradigm vs path activation study")
    parser.add_argument("--n_paradigm", type=int, default=80)
    parser.add_argument("--n_path", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    set_seed(args.seed)
    prompts = collect_prompts(args.n_paradigm, args.n_path, args.seed)
    RESULTS_DIR.mkdir(exist_ok=True)
    prompts_path = RESULTS_DIR / "prompts.jsonl"
    with prompts_path.open("w", encoding="utf-8") as f:
        for item in prompts:
            record = {
                "prompt_type": item.prompt_type,
                "source_dataset": item.source_dataset,
                "source_id": item.source_id,
                "text": item.text,
                "metadata": item.metadata,
            }
            f.write(json.dumps(record) + "\n")
    analyzer = ActivationAnalyzer(
        model_name=args.model,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=args.device,
    )
    metrics = analyzer.analyze(prompts)

    per_prompt_df = pd.DataFrame(metrics["per_prompt"])
    per_layer_df = pd.DataFrame(metrics["per_layer"])
    layer_pairs_df = pd.DataFrame(metrics["layer_pairs"])

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    per_prompt_path = RESULTS_DIR / "per_prompt_metrics.csv"
    per_layer_path = RESULTS_DIR / "per_layer_metrics.csv"
    layer_pairs_path = RESULTS_DIR / "layer_pair_metrics.csv"

    per_prompt_df.to_csv(per_prompt_path, index=False)
    per_layer_df.to_csv(per_layer_path, index=False)
    layer_pairs_df.to_csv(layer_pairs_path, index=False)

    summary = summarize_metrics(per_prompt_df)
    correlations = length_correlations(per_prompt_df)

    save_json(
        {
            "generated_at": datetime.now(UTC).isoformat(),
            "n_paradigm": args.n_paradigm,
            "n_path": args.n_path,
            "model": args.model,
            "seed": args.seed,
            "torch_device": analyzer.device,
            "summary": summary,
            "length_correlations": correlations,
        },
        RESULTS_DIR / "analysis_summary.json",
    )

    for metric, meta in METRIC_SPECS.items():
        plot_metric(per_prompt_df, metric, meta["label"], PLOTS_DIR / f"{metric}.png")

    layer_globality = per_layer_df.groupby(["prompt_type", "layer"], as_index=False)["globality"].mean()
    plot_layer_curves(layer_globality, "globality", "Mean Globality", PLOTS_DIR / "globality_by_layer.png")

    layer_locality = per_layer_df.groupby(["prompt_type", "layer"], as_index=False)["locality"].mean()
    plot_layer_curves(layer_locality, "locality", "Mean Locality (CV)", PLOTS_DIR / "locality_by_layer.png")

    pair_means = layer_pairs_df.groupby(["prompt_type", "layer_from"], as_index=False)["persistence"].mean()
    plot_persistence_pairs(pair_means, PLOTS_DIR / "persistence_by_layer_pair.png")

    per_prompt_df.to_parquet(RESULTS_DIR / "per_prompt_metrics.parquet", index=False)
    per_layer_df.to_parquet(RESULTS_DIR / "per_layer_metrics.parquet", index=False)
    layer_pairs_df.to_parquet(RESULTS_DIR / "layer_pair_metrics.parquet", index=False)

    print("Saved metrics to:", per_prompt_path)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
