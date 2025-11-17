"""Utilities for constructing prompts and computing activation metrics."""
from __future__ import annotations

import dataclasses
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from datasets import Dataset, load_dataset
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class PromptExample:
    """Container for a single prompt."""

    text: str
    prompt_type: str  # "paradigm" or "path"
    source_dataset: str
    source_id: str
    metadata: Dict[str, str]


def set_seed(seed: int = 42) -> None:
    """Set seeds across random, numpy, and torch for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sample_dataset(ds: Dataset, n_samples: int, seed: int) -> Dataset:
    if len(ds) < n_samples:
        raise ValueError(f"Requested {n_samples} samples but dataset has only {len(ds)} rows")
    return ds.shuffle(seed=seed).select(range(n_samples))


def build_paradigm_prompts(n_samples: int, seed: int = 42) -> List[PromptExample]:
    """Construct prompts from DailyDilemmas (paradigm conflicts)."""

    ds = load_dataset(
        "kellycyy/daily_dilemmas",
        "Dilemmas_with_values_aggregated",
        split="test",
    )
    sampled = _sample_dataset(ds, n_samples, seed)
    prompts: List[PromptExample] = []
    for row in sampled:
        values = row.get("values_aggregated", "unknown values")
        prompt = (
            "You are advising a person facing a conceptual conflict.\n"
            f"Situation: {row['dilemma_situation']}\n"
            f"Consider taking the action: {row['action']}.\n"
            f"Values in conflict: {values}.\n"
            "Reason step-by-step before deciding what paradigm should guide the action."
        )
        prompts.append(
            PromptExample(
                text=prompt,
                prompt_type="paradigm",
                source_dataset="daily_dilemmas",
                source_id=str(row["idx"]),
                metadata={
                    "action_type": str(row.get("action_type", "")),
                    "topic_group": str(row.get("topic_group", "")),
                },
            )
        )
    return prompts


def build_path_prompts(n_samples: int, gini_threshold: float = 0.45, seed: int = 42) -> List[PromptExample]:
    """Construct prompts from ChaosNLI MNLI portion (path-level ambiguity)."""

    ds = load_dataset("metaeval/chaos-mnli-ambiguity", split="train")
    filtered = ds.filter(lambda ex: float(ex["gini"]) < gini_threshold)
    sampled = _sample_dataset(filtered, n_samples, seed)
    prompts: List[PromptExample] = []
    for row in sampled:
        prompt = (
            "You are checking entailment under uncertainty.\n"
            f"Premise: {row['premise']}\n"
            f"Hypothesis: {row['hypothesis']}\n"
            "Question: Is the hypothesis entailed, contradicted, or neutral relative to the premise? "
            "Explain the competing reasoning paths before choosing."
        )
        prompts.append(
            PromptExample(
                text=prompt,
                prompt_type="path",
                source_dataset="chaos_mnli",
                source_id=str(row["uid"]),
                metadata={
                    "gini": f"{row['gini']:.4f}",
                    "entropy": f"{row['entropy']:.4f}",
                },
            )
        )
    return prompts


class ActivationAnalyzer:
    """Handles model loading and activation metric computation."""

    def __init__(
        self,
        model_name: str = "gpt2",
        device: str | None = None,
        max_length: int = 256,
        batch_size: int = 4,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def _chunk(self, seq: Sequence[PromptExample]) -> Iterable[List[PromptExample]]:
        for idx in range(0, len(seq), self.batch_size):
            yield list(seq[idx : idx + self.batch_size])

    @staticmethod
    def _cosine_similarity(a: Tensor, b: Tensor) -> Tensor:
        a_norm = torch.nn.functional.normalize(a, dim=-1)
        b_norm = torch.nn.functional.normalize(b, dim=-1)
        return (a_norm * b_norm).sum(dim=-1)

    def analyze(self, prompts: Sequence[PromptExample]) -> Dict[str, List[Dict[str, float]]]:
        """Return per-prompt and per-layer metrics."""

        per_prompt: List[Dict[str, float]] = []
        per_layer: List[Dict[str, float]] = []
        layer_pair: List[Dict[str, float]] = []

        with torch.no_grad():
            for batch in self._chunk(prompts):
                enc = self.tokenizer(
                    [item.text for item in batch],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                outputs = self.model(**enc, output_hidden_states=True)
                hidden_states = outputs.hidden_states[1:]  # skip embeddings
                tokens = torch.stack(hidden_states)  # (L, B, S, H)
                mask = enc["attention_mask"]  # (B, S)
                mask = mask.to(tokens.dtype)
                mask_expanded = mask.unsqueeze(0).unsqueeze(-1)
                token_counts = mask.sum(dim=1).clamp(min=1.0)
                token_counts_layer = token_counts.view(1, -1, 1)

                layer_means = (tokens * mask_expanded).sum(dim=2) / token_counts_layer
                token_norms = torch.linalg.norm(tokens, dim=-1)  # (L, B, S)
                mean_token_norm = (token_norms * mask.unsqueeze(0)).sum(dim=2) / token_counts.view(1, -1)
                mean_vectors_norm = torch.linalg.norm(layer_means, dim=-1)
                globality = mean_vectors_norm / (mean_token_norm + 1e-8)

                diffs = token_norms - mean_token_norm.unsqueeze(-1)
                sq = (diffs**2) * mask.unsqueeze(0)
                denom = torch.clamp(token_counts.view(1, -1) - 1.0, min=1.0)
                variance = sq.sum(dim=2) / denom
                locality = torch.sqrt(variance + 1e-8) / (mean_token_norm + 1e-8)

                persistence = self._cosine_similarity(layer_means[:-1], layer_means[1:])

                seq_lens = token_counts.cpu().tolist()
                for idx, item in enumerate(batch):
                    per_prompt.append(
                        {
                            "prompt_type": item.prompt_type,
                            "source_dataset": item.source_dataset,
                            "source_id": item.source_id,
                            "sequence_length": float(seq_lens[idx]),
                            "globality_mean": float(globality[:, idx].mean().cpu()),
                            "locality_cv": float(locality[:, idx].mean().cpu()),
                            "persistence_mean": float(persistence[:, idx].mean().cpu()),
                        }
                    )
                    for layer_idx in range(tokens.size(0)):
                        per_layer.append(
                            {
                                "prompt_type": item.prompt_type,
                                "layer": layer_idx + 1,
                                "globality": float(globality[layer_idx, idx].cpu()),
                                "locality": float(locality[layer_idx, idx].cpu()),
                            }
                        )
                    for layer_idx in range(persistence.size(0)):
                        layer_pair.append(
                            {
                                "prompt_type": item.prompt_type,
                                "layer_from": layer_idx + 1,
                                "layer_to": layer_idx + 2,
                                "persistence": float(persistence[layer_idx, idx].cpu()),
                            }
                        )
        return {
            "per_prompt": per_prompt,
            "per_layer": per_layer,
            "layer_pairs": layer_pair,
        }


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
